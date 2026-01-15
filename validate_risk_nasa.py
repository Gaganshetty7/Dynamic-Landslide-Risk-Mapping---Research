import os
import traceback
import random
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import matplotlib.pyplot as plt
from shapely.geometry import Point
from sklearn.metrics import roc_curve, auc, confusion_matrix, classification_report

def sample_raster(raster_path, points):
    """Sample raster values at point locations using rasterio."""
    with rasterio.open(raster_path) as src:
        coords = [(pt.x, pt.y) for pt in points.geometry]
        return [val[0] for val in src.sample(coords)]

def get_valid_control_points(risk_map_path, n_points):
    """Generate control points by sampling valid pixels using CPU."""
    with rasterio.open(risk_map_path) as src:
        data = src.read(1)
        nodata = src.nodata if src.nodata is not None else -9999
        mask = data != nodata
        rows, cols = np.where(mask)
        xs, ys = src.transform * (cols, rows)
        all_points = list(zip(xs, ys))

    if n_points > len(all_points):
        print(f"[WARNING] Requested {n_points} control points but only {len(all_points)} valid pixels available.")
        n_points = len(all_points)

    sampled_coords = random.sample(all_points, n_points)
    return [Point(xy) for xy in sampled_coords]

def validate_dynamic_risk(
    date_str,
    risk_map_path,
    output_dir,
):
    """CPU-based validation - saves CSV, ROC plot, and summary text."""
    print(f"\n=== CPU VALIDATION for {date_str} ===")
    try:
        # Parse date and extract year
        fixed = pd.to_datetime(date_str, dayfirst=True)
        year = fixed.year

        # Build CSV path dynamically
        events_csv = f"india specific events/india_{year}_events.csv"
        
        val_dir = os.path.join(output_dir, "validation")
        os.makedirs(val_dir, exist_ok=True)
        csv_out = os.path.join(val_dir, f"validation_{fixed.strftime('%Y%m%d')}.csv")
        roc_out = os.path.join(val_dir, f"roc_{fixed.strftime('%Y%m%d')}.png")
        summary_txt = os.path.join(val_dir, f"validation_summary_{fixed.strftime('%Y%m%d')}.txt")

        # Load and filter events
        events = pd.read_csv(events_csv, parse_dates=["event_date"])
        print(f"[INFO] Loaded {len(events)} total events.")
        events = events.dropna(subset=["latitude","longitude","event_date"])
        events = events[events["country_code"] == "IN"]
        events = events[events["event_date"].dt.date == fixed.date()]
        print(f"[INFO] {len(events)} events for {date_str}.")
        if events.empty:
            print("[WARN] No events; skip.")
            return

        # Sample event risk
        gdf_events = gpd.GeoDataFrame(
            events,
            geometry=gpd.points_from_xy(events.longitude, events.latitude),
            crs="EPSG:4326"
        )
        print("[INFO] Sampling event locations...")
        ev_vals = sample_raster(risk_map_path, gdf_events)
        gdf_events["risk_value"] = ev_vals

        # Filter valid events
        nodata = -9999.0
        before = len(gdf_events)
        gdf_events = gdf_events[~np.isclose(gdf_events["risk_value"], nodata)]
        gdf_events = gdf_events.dropna(subset=["risk_value"])
        after = len(gdf_events)
        print(f"[INFO] Valid event samples: {after} (filtered {before-after})")
        if after == 0:
            print("[ERROR] No valid event samples; abort.")
            return

        # Generate and sample control points
        print("[INFO] Generating control points...")
        n_ctrl = after * 5
        control_points = get_valid_control_points(risk_map_path, n_ctrl)
        if not control_points:
            print("[ERROR] No control points; abort.")
            return
        gdf_controls = gpd.GeoDataFrame(geometry=control_points, crs="EPSG:4326")
        print("[INFO] Sampling control points...")
        ctrl_vals = sample_raster(risk_map_path, gdf_controls)
        gdf_controls["risk_value"] = ctrl_vals

        # Filter valid controls
        before_c = len(gdf_controls)
        gdf_controls = gdf_controls[~np.isclose(gdf_controls["risk_value"], nodata)]
        gdf_controls = gdf_controls.dropna(subset=["risk_value"])
        after_c = len(gdf_controls)
        print(f"[INFO] Valid control samples: {after_c} (filtered {before_c-after_c})")
        if after_c == 0:
            print("[ERROR] No valid control samples; abort.")
            return

        # Combine and save validation CSV
        gdf_events["label"] = 1
        gdf_controls["label"] = 0
        df = pd.concat([
            gdf_events[["event_date","risk_value","label"]],
            gdf_controls[["risk_value","label"]].assign(event_date=fixed)
        ], ignore_index=True)
        df.to_csv(csv_out, index=False)
        print(f"[INFO] Saved validation CSV: {csv_out}")

        # Compute metrics
        y_true = df["label"].astype(int)
        y_score = df["risk_value"].astype(float)
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = auc(fpr, tpr)
        cm = confusion_matrix(y_true, (y_score>=0.6).astype(int))
        cr = classification_report(y_true, (y_score>=0.6).astype(int))

        # Print and save summary
        print(f"[RESULT] AUC: {roc_auc:.3f}")
        print("[RESULT] Confusion Matrix:")
        print(cm)
        print("[RESULT] Classification Report:")
        print(cr)
        with open(summary_txt, "w") as f:
            f.write(f"[RESULT] AUC: {roc_auc:.3f}\n\n")
            f.write("[RESULT] Confusion Matrix:\n")
            f.write(np.array2string(cm) + "\n\n")
            f.write("[RESULT] Classification Report:\n")
            f.write(cr)
        print(f"[INFO] Saved validation summary: {summary_txt}")

        # Plot ROC curve
        plt.figure()
        plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
        plt.plot([0,1],[0,1],"k--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC Curve for {date_str}")
        plt.legend(loc="lower right")
        plt.savefig(roc_out)
        plt.close()
        print(f"[INFO] Saved ROC plot: {roc_out}")
        print("=== VALIDATION COMPLETED SUCCESSFULLY ===")

    except Exception as e:
        print(f"[FATAL] Validation failed: {e}")
        traceback.print_exc()
        raise

# Alias for compatibility
validate_dynamic_risk_gpu = validate_dynamic_risk
