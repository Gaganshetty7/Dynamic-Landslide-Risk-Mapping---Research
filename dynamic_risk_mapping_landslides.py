#!/usr/bin/env python3
"""
Dynamic Landslide Risk Mapping System
Combines ILSM static susceptibility with real-time rainfall data
Author: Research Team
Date: September 2025
"""
import os
import cupy as cp
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.windows import Window
import xarray as xr
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def get_imd_rainfall_factor(rainfall_mm):
    """Get rainfall multiplication factor based on IMD categories"""
    if rainfall_mm <= 7.5:
        return 1.0
    elif rainfall_mm <= 15.5:
        return 1.2
    elif rainfall_mm <= 64.4:
        return 1.5
    elif rainfall_mm <= 115.5:
        return 2.0
    elif rainfall_mm <= 204.4:
        return 2.5
    else:
        return 3.0

def get_72h_antecedent_factor(rainfall_72h_mm):
    """Additional factor based on 72-hour cumulative rainfall"""
    if rainfall_72h_mm <= 50:
        return 1.0
    elif rainfall_72h_mm <= 100:
        return 1.1
    elif rainfall_72h_mm <= 200:
        return 1.2
    elif rainfall_72h_mm <= 300:
        return 1.3
    else:
        return 1.4

def resample_rainfall_to_ilsm(rain_path, ref_profile, output_path):
    """Resample rainfall data to match ILSM grid resolution"""
    try:
        with rasterio.open(rain_path) as src:
            data = np.empty((ref_profile['height'], ref_profile['width']), dtype=np.float32)
            reproject(
                source=rasterio.band(src, 1),
                destination=data,
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=ref_profile['transform'],
                dst_crs=ref_profile['crs'],
                resampling=Resampling.bilinear,
                dst_nodata=-9999
            )
        profile = ref_profile.copy()
        profile.update(dtype='float32', count=1, nodata=-9999)
        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(data, 1)
        print(f"Successfully resampled rainfall to: {output_path}")
    except Exception as e:
        print(f"Error in resampling: {e}")
        raise

def process_rainfall_data(nc_path, target_date, output_dir, rain_var='rain'):
    """Process IMD rainfall NetCDF data for 24h and 72h cumulative values"""
    try:
        temp_24h = os.path.join(output_dir, "temp_rain_24h.tif")
        temp_72h = os.path.join(output_dir, "temp_rain_72h_avg.tif")
        with xr.open_dataset(nc_path) as ds:
            # Check available variables, fallback to first if 'rain' not present
            if rain_var not in ds.data_vars:
                vars_available = list(ds.data_vars)
                if vars_available:
                    rain_var = vars_available[0]
                    print(f"Using variable '{rain_var}' from NetCDF instead of 'rain'")
                else:
                    raise ValueError("No data variables found in NetCDF.")
            time_values = ds['TIME'].values
            target_datetime = np.datetime64(target_date)
            time_diffs = np.abs(time_values - target_datetime)
            idx = np.argmin(time_diffs)
            print(f"Processing rainfall for: {time_values[idx]}")
            rain_24h = ds[rain_var].isel(TIME=idx)
            start_idx = max(0, idx - 2)
            rain_72h_sum = ds[rain_var].isel(TIME=slice(start_idx, idx + 1)).sum(dim='TIME')
            rain_24h.rio.set_spatial_dims('LONGITUDE', 'LATITUDE').rio.write_crs('EPSG:4326').rio.to_raster(temp_24h)
            rain_72h_sum.rio.set_spatial_dims('LONGITUDE', 'LATITUDE').rio.write_crs('EPSG:4326').rio.to_raster(temp_72h)
        return temp_24h, temp_72h
    except Exception as e:
        print(f"Error processing rainfall data: {e}")
        raise

def compute_dynamic_risk_chunked(ilsm_path, rain_24h_path, rain_72h_path, output_path, chunk_size=1024):
    """Compute dynamic landslide risk using chunked processing for memory efficiency with friendly progress output"""
    try:
        with rasterio.open(ilsm_path) as ilsm_src, rasterio.open(rain_24h_path) as rain_24h_src, rasterio.open(rain_72h_path) as rain_72h_src:
            profile = ilsm_src.profile.copy()
            profile.update(dtype='float32', nodata=-9999)
            total_rows = ilsm_src.height
            total_cols = ilsm_src.width
            total_chunks_row = (total_rows + chunk_size - 1) // chunk_size
            total_chunks_col = (total_cols + chunk_size - 1) // chunk_size
            total_chunks = total_chunks_row * total_chunks_col
            chunk_counter = 0

            with rasterio.open(output_path, 'w', **profile) as dst:
                for row in range(0, total_rows, chunk_size):
                    for col in range(0, total_cols, chunk_size):
                        window = Window(col_off=col, row_off=row,
                                        width=min(chunk_size, total_cols - col),
                                        height=min(chunk_size, total_rows - row))
                        ilsm_data = ilsm_src.read(1, window=window).astype(np.float32)
                        rain_24h_data = rain_24h_src.read(1, window=window).astype(np.float32)
                        rain_72h_data = rain_72h_src.read(1, window=window).astype(np.float32)
                        valid_mask = (ilsm_data != ilsm_src.nodata) & \
                                     (rain_24h_data != rain_24h_src.nodata) & \
                                     (rain_72h_data != rain_72h_src.nodata) & \
                                     (ilsm_data >= 0) & (ilsm_data <= 1)
                        rain_factor_24h = np.vectorize(get_imd_rainfall_factor)(rain_24h_data)
                        rain_factor_72h = np.vectorize(get_72h_antecedent_factor)(rain_72h_data)
                        combined_factor = rain_factor_24h * rain_factor_72h
                        dynamic_risk_chunk = np.full_like(ilsm_data, -9999, dtype=np.float32)
                        dynamic_risk_chunk[valid_mask] = np.clip(ilsm_data[valid_mask] * combined_factor[valid_mask], 0, 3)
                        dst.write(dynamic_risk_chunk, 1, window=window)

                        chunk_counter += 1
                        progress_pct = (chunk_counter / total_chunks) * 100
                        print(f"Processing dynamic landslide risk... {progress_pct:.1f}% complete", end='\r', flush=True)

            print()  # Newline after completion
            print(f"Dynamic risk map successfully saved to: {output_path}")
    except Exception as e:
        print(f"Error computing dynamic risk: {e}")
        raise

def compute_dynamic_risk_chunked_gpu(ilsm_path, rain_24h_path, rain_72h_path, output_path, chunk_size=1024):
    try:
        import sys
        with rasterio.open(ilsm_path) as ilsm_src, \
             rasterio.open(rain_24h_path) as rain_24h_src, \
             rasterio.open(rain_72h_path) as rain_72h_src:
            
            profile = ilsm_src.profile.copy()
            profile.update(dtype='float32', nodata=-9999)
            total_rows = ilsm_src.height
            total_cols = ilsm_src.width
            total_chunks_row = (total_rows + chunk_size - 1) // chunk_size
            total_chunks_col = (total_cols + chunk_size - 1) // chunk_size
            total_chunks = total_chunks_row * total_chunks_col
            chunk_counter = 0

            with rasterio.open(output_path, 'w', **profile) as dst:
                for row in range(0, total_rows, chunk_size):
                    for col in range(0, total_cols, chunk_size):
                        window = Window(col_off=col, row_off=row,
                                        width=min(chunk_size, total_cols - col),
                                        height=min(chunk_size, total_rows - row))
                        
                        # Read data as numpy arrays
                        ilsm_data_np = ilsm_src.read(1, window=window).astype(np.float32)
                        rain_24h_np = rain_24h_src.read(1, window=window).astype(np.float32)
                        rain_72h_np = rain_72h_src.read(1, window=window).astype(np.float32)
                        
                        # Transfer to GPU arrays
                        ilsm_data = cp.asarray(ilsm_data_np)
                        rain_24h = cp.asarray(rain_24h_np)
                        rain_72h = cp.asarray(rain_72h_np)
                        
                        # Valid mask on GPU
                        valid_mask = (ilsm_data != ilsm_src.nodata) & \
                                     (rain_24h != rain_24h_src.nodata) & \
                                     (rain_72h != rain_72h_src.nodata) & \
                                     (ilsm_data >= 0) & (ilsm_data <= 1)
                        
                        # GPU vectorized rainfall factors
                        rain_factor_24h = cp.where(rain_24h <= 7.5, 1.0,
                                         cp.where(rain_24h <= 15.5, 1.2,
                                         cp.where(rain_24h <= 64.4, 1.5,
                                         cp.where(rain_24h <= 115.5, 2.0,
                                         cp.where(rain_24h <= 204.4, 2.5, 3.0)))))
                        
                        rain_factor_72h = cp.where(rain_72h <= 50, 1.0,
                                         cp.where(rain_72h <= 100, 1.1,
                                         cp.where(rain_72h <= 200, 1.2,
                                         cp.where(rain_72h <= 300, 1.3, 1.4))))
                        
                        combined_factor = rain_factor_24h * rain_factor_72h
                        
                        dynamic_risk_chunk = cp.full(ilsm_data.shape, -9999, dtype=cp.float32)
                        dynamic_risk_chunk[valid_mask] = cp.clip(ilsm_data[valid_mask] * combined_factor[valid_mask], 0, 3)
                        
                        # Transfer back to CPU numpy array for writing
                        dynamic_risk_chunk_np = cp.asnumpy(dynamic_risk_chunk)
                        
                        dst.write(dynamic_risk_chunk_np, 1, window=window)
                        
                        chunk_counter += 1
                        progress_pct = (chunk_counter / total_chunks) * 100
                        print(f"Processing dynamic landslide risk... {progress_pct:.1f}% complete", end='\r', flush=True)
            
            print()  # Newline after completion
            print(f"Dynamic risk map successfully saved to: {output_path}")
    except Exception as e:
        print(f"Error computing dynamic risk with GPU: {e}")
        raise


def main_workflow(target_date):
    """Main workflow function, takes only target_date as argument"""
    ILSM_PATH = "data/ILSM (GeoTIFF) data files/probability.tif"
    year = target_date.year
    IMD_NETCDF_PATH = f"data/Rainfall_Data _dailyhourly_from_IMD_0.25_grid/RF25_ind{year}_rfp25.nc"
    date_str = target_date.strftime("%d_%m_%Y")
    OUTPUT_DIR = os.path.join("all_outputs", date_str)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("DYNAMIC LANDSLIDE RISK MAPPING SYSTEM")
    print("=" * 60)
    print(f"Target Date: {target_date.strftime('%Y-%m-%d')}")
    print(f"ILSM Path: {ILSM_PATH}")
    print(f"Rainfall Data: {IMD_NETCDF_PATH}")
    print(f"Output Directory: {OUTPUT_DIR}")

    if not os.path.exists(ILSM_PATH):
        raise FileNotFoundError(f"ILSM file not found: {ILSM_PATH}")
    if not os.path.exists(IMD_NETCDF_PATH):
        raise FileNotFoundError(f"Rainfall data file not found: {IMD_NETCDF_PATH}")

    rain_24h_resampled = os.path.join(OUTPUT_DIR, "rain_24h_resampled.tif")
    rain_72h_resampled = os.path.join(OUTPUT_DIR, "rain_72h_avg_resampled.tif")
    dynamic_risk_path = os.path.join(OUTPUT_DIR, f"dynamic_risk_map_{target_date.strftime('%d-%m-%Y')}.tif")

    temp_24h, temp_72h = None, None
    try:
        print("\n1. Processing rainfall data...")
        temp_24h, temp_72h = process_rainfall_data(IMD_NETCDF_PATH, target_date, OUTPUT_DIR)
        print("\n2. Reading ILSM reference...")
        with rasterio.open(ILSM_PATH) as src:
            ref_profile = src.profile
        print("\n3. Resampling rainfall data to ILSM resolution...")
        resample_rainfall_to_ilsm(temp_24h, ref_profile, rain_24h_resampled)
        resample_rainfall_to_ilsm(temp_72h, ref_profile, rain_72h_resampled)
        print("\n4. Computing dynamic landslide risk...")
        compute_dynamic_risk_chunked_gpu(ILSM_PATH, rain_24h_resampled, rain_72h_resampled, dynamic_risk_path)
        print("\n" + "=" * 60)
        print("SUCCESS: Dynamic risk map generated!")
        print(f"Output: {dynamic_risk_path}")
        print("=" * 60)

        return dynamic_risk_path, OUTPUT_DIR
    except Exception as e:
        print(f"\nERROR in main workflow: {e}")
        raise
    finally:
        for temp_file in [temp_24h, temp_72h]:
            if temp_file and os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                    print(f"Cleaned up: {temp_file}")
                except:
                    pass
