"""
Step 1: Parse MIT Last Mile route_data.json + package_data.json + travel_times.json
Outputs flat CSVs ready for partitioning and Arena import.
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path

# ── Adjust these paths to your local dataset ──────────────────────────────────
# DATA_DIR = Path("data")   # folder containing route_data.json etc.
# OUT_DIR  = Path("arena_inputs")
# OUT_DIR.mkdir(exist_ok=True)

DATA_DIR = Path(__file__).resolve().parent
OUT_DIR = DATA_DIR / "arena_inputs"
OUT_DIR.mkdir(exist_ok=True)
# or if the JSON files are actually in a child folder:
# DATA_DIR = Path(__file__).resolve().parent / "data"
# ──────────────────────────────────────────────────────────────────────────────

# ---------- 1.1  Load raw JSON ------------------------------------------------
# with open(DATA_DIR / "route_data.json")   as f: route_data   = json.load(f)
# with open(DATA_DIR / "package_data.json") as f: package_data = json.load(f)
# with open(DATA_DIR / "travel_times.json") as f: travel_times = json.load(f)

def load_json(filename):
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing JSON file: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

route_data = load_json("route_data.json")
package_data = load_json("package_data.json")
travel_times = load_json("travel_times.json")

# ---------- 1.2  Build STOPS table --------------------------------------------
stop_rows = []
for route_id, rd in route_data.items():
    station = rd["station_code"]
    depart  = rd["departure_time_utc"]
    cap_cm3 = rd["executor_capacity_cm3"]
    score   = rd.get("route_score", "Unknown")
    for stop_id, sd in rd["stops"].items():
        stop_rows.append({
            "route_id"     : route_id,
            "station_code" : station,
            "departure_utc": depart,
            "vehicle_cap_cm3": cap_cm3,
            "route_score"  : score,
            "stop_id"      : stop_id,
            "lat"          : sd["lat"],
            "lng"          : sd["lng"],
            "stop_type"    : sd["type"],          # Station | Dropoff
            "zone_id"      : sd.get("zone_id",""),
        })

stops_df = pd.DataFrame(stop_rows)
stops_df.to_csv(OUT_DIR / "stops_flat.csv", index=False)
print(f"Stops table: {len(stops_df)} rows")

# ---------- 1.3  Build PACKAGES table ----------------------------------------
pkg_rows = []
for route_id, stops in package_data.items():
    for stop_id, pkgs in stops.items():
        for pkg_id, pd_ in pkgs.items():
            tw = pd_.get("time_window", {})
            dims = pd_.get("dimensions", {})
            pkg_rows.append({
                "route_id"   : route_id,
                "stop_id"    : stop_id,
                "package_id" : pkg_id,
                "scan_status": pd_.get("scan_status",""),
                "service_time_s": pd_.get("planned_service_time_seconds", np.nan),
                "tw_start"   : tw.get("start_time_utc",""),
                "tw_end"     : tw.get("end_time_utc",""),
                "depth_cm"   : dims.get("depth_cm", np.nan),
                "height_cm"  : dims.get("height_cm", np.nan),
                "width_cm"   : dims.get("width_cm", np.nan),
            })

pkgs_df = pd.DataFrame(pkg_rows)
pkgs_df["volume_cm3"] = pkgs_df["depth_cm"] * pkgs_df["height_cm"] * pkgs_df["width_cm"]
pkgs_df.to_csv(OUT_DIR / "packages_flat.csv", index=False)
print(f"Packages table: {len(pkgs_df)} rows")

# ---------- 1.4  Build TRAVEL TIMES table ------------------------------------
tt_rows = []
for route_id, matrix in travel_times.items():
    for origin, dests in matrix.items():
        for dest, secs in dests.items():
            tt_rows.append({
                "route_id": route_id,
                "origin"  : origin,
                "dest"    : dest,
                "travel_s": float(secs),
            })

tt_df = pd.DataFrame(tt_rows)
tt_df.to_csv(OUT_DIR / "travel_times_flat.csv", index=False)
print(f"Travel times table: {len(tt_df)} rows")

# ---------- 1.5  Per-stop aggregated service time (sum across packages) ------
stop_service = (
    pkgs_df.groupby(["route_id","stop_id"])["service_time_s"]
           .sum()
           .reset_index()
           .rename(columns={"service_time_s":"total_service_s"})
)
stops_df = stops_df.merge(stop_service, on=["route_id","stop_id"], how="left")
stops_df["total_service_s"].fillna(0, inplace=True)
stops_df.to_csv(OUT_DIR / "stops_with_service.csv", index=False)

# ---------- 1.6  Summary stats for Arena distribution fitting ----------------
dropoffs = stops_df[stops_df["stop_type"] == "Dropoff"]
summary = {
    "service_time_mean_s" : dropoffs["total_service_s"].mean(),
    "service_time_std_s"  : dropoffs["total_service_s"].std(),
    "service_time_min_s"  : dropoffs["total_service_s"].min(),
    "service_time_max_s"  : dropoffs["total_service_s"].max(),
    "travel_time_mean_s"  : tt_df[tt_df["travel_s"]>0]["travel_s"].mean(),
    "travel_time_std_s"   : tt_df[tt_df["travel_s"]>0]["travel_s"].std(),
    "n_routes"            : stops_df["route_id"].nunique(),
    "n_stops_per_route_mean": stops_df.groupby("route_id").size().mean(),
    "n_pkgs_per_stop_mean": pkgs_df.groupby(["route_id","stop_id"]).size().mean(),
}
pd.Series(summary).to_csv(OUT_DIR / "summary_stats.csv", header=["value"])
print("\n── Summary Stats ──")
for k,v in summary.items():
    print(f"  {k}: {v:.2f}")

print("\n✓ Parsing complete. Files written to:", OUT_DIR)
