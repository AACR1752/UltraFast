"""
Step 2: Region Partitioning
    - Method A: Voronoi  (scipy)
    - Method B: Rectangular grid seeding
    - Method C: MIT native zone_id  (baseline)

Outputs per-stop zone assignments and per-zone summary stats for Arena.
"""

import pandas as pd
import numpy as np
from scipy.spatial import Voronoi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

OUT_DIR = Path("arena_inputs")
stops_df = pd.read_csv(OUT_DIR / "stops_with_service.csv")

# Use only Dropoff stops (exclude depot stops) for spatial analysis
dropoffs = stops_df[stops_df["stop_type"] == "Dropoff"].copy()

# ══════════════════════════════════════════════════════════════════════════════
# Helper: pick depot locations (one per unique station_code)
# ══════════════════════════════════════════════════════════════════════════════
depots = (
    stops_df[stops_df["stop_type"] == "Station"]
    .groupby("station_code")[["lat","lng"]]
    .mean()
    .reset_index()
)
print(f"Depots found: {len(depots)}\n{depots.to_string()}\n")

# ══════════════════════════════════════════════════════════════════════════════
# METHOD A — VORONOI partitioning around depot centroids
# ══════════════════════════════════════════════════════════════════════════════
def assign_voronoi(df, depot_df, method_col="voronoi_zone"):
    """Assign each stop to its nearest depot (Voronoi cell by nearest-seed)."""
    coords   = df[["lat","lng"]].values
    seeds    = depot_df[["lat","lng"]].values
    # Compute distance from every stop to every depot
    # Using simple Euclidean on lat/lng (fine for relative comparisons)
    dists = np.linalg.norm(
        coords[:, None, :] - seeds[None, :, :], axis=2
    )  # shape (n_stops, n_depots)
    nearest = np.argmin(dists, axis=1)
    df = df.copy()
    df[method_col] = depot_df["station_code"].values[nearest]
    return df

dropoffs = assign_voronoi(dropoffs, depots, "voronoi_zone")
print("Voronoi assignment done.")

# ══════════════════════════════════════════════════════════════════════════════
# METHOD B — RECTANGULAR GRID seeding
#   Divide the bounding box into N_ROWS × N_COLS grid cells
# ══════════════════════════════════════════════════════════════════════════════
N_ROWS, N_COLS = 3, 3   # → 9 zones; adjust to match number of depots or desired granularity

lat_min, lat_max = dropoffs["lat"].min(), dropoffs["lat"].max()
lng_min, lng_max = dropoffs["lng"].min(), dropoffs["lng"].max()

lat_edges = np.linspace(lat_min, lat_max, N_ROWS + 1)
lng_edges = np.linspace(lng_min, lng_max, N_COLS + 1)

def assign_rect_grid(df, lat_edges, lng_edges):
    df = df.copy()
    row_idx = np.digitize(df["lat"].values, lat_edges[1:-1])   # 0-indexed row
    col_idx = np.digitize(df["lng"].values, lng_edges[1:-1])   # 0-indexed col
    df["rect_zone"] = [f"R{r}C{c}" for r,c in zip(row_idx, col_idx)]
    return df

dropoffs = assign_rect_grid(dropoffs, lat_edges, lng_edges)
print("Rectangular grid assignment done.")

# ══════════════════════════════════════════════════════════════════════════════
# METHOD C — Native zone_id (MIT baseline, already in data)
# ══════════════════════════════════════════════════════════════════════════════
# Extract the high-level zone (numeral before the dash)
dropoffs["native_zone"] = dropoffs["zone_id"].str.split("-").str[0]
print("Native zone assignment done.")

# ══════════════════════════════════════════════════════════════════════════════
# Compute per-zone Arena-ready summary statistics for each method
# ══════════════════════════════════════════════════════════════════════════════
def zone_summary(df, zone_col, method_name):
    grp = df.groupby(zone_col).agg(
        n_stops        = ("stop_id",        "count"),
        mean_service_s = ("total_service_s","mean"),
        std_service_s  = ("total_service_s","std"),
        total_service_s= ("total_service_s","sum"),
        centroid_lat   = ("lat",            "mean"),
        centroid_lng   = ("lng",            "mean"),
    ).reset_index()
    grp.rename(columns={zone_col: "zone"}, inplace=True)
    grp["method"] = method_name
    # Arrival rate: routes per zone (proxy = stops / mean stops per route)
    # We'll use stops count as a demand weight
    return grp

voronoi_summary = zone_summary(dropoffs, "voronoi_zone",  "Voronoi")
rect_summary    = zone_summary(dropoffs, "rect_zone",     "Rectangular")
native_summary  = zone_summary(dropoffs, "native_zone",   "Native")

all_summaries = pd.concat([voronoi_summary, rect_summary, native_summary])
all_summaries.to_csv(OUT_DIR / "zone_summaries.csv", index=False)
print(f"\nZone summaries written → zone_summaries.csv")
print(all_summaries.to_string())

# ══════════════════════════════════════════════════════════════════════════════
# Per-zone travel time stats (for Arena's travel-between-stops delay)
# ══════════════════════════════════════════════════════════════════════════════
tt_df    = pd.read_csv(OUT_DIR / "travel_times_flat.csv")
# Map each stop to its voronoi zone for intra/inter zone travel analysis
stop_zone_map = dropoffs.set_index(["route_id","stop_id"])["voronoi_zone"].to_dict()

tt_df["origin_zone"] = tt_df.apply(
    lambda r: stop_zone_map.get((r["route_id"], r["origin"]), "Unknown"), axis=1)
tt_df["dest_zone"]   = tt_df.apply(
    lambda r: stop_zone_map.get((r["route_id"], r["dest"]),   "Unknown"), axis=1)

intra_tt = tt_df[
    (tt_df["origin_zone"] == tt_df["dest_zone"]) & (tt_df["travel_s"] > 0)
]
inter_tt = tt_df[
    (tt_df["origin_zone"] != tt_df["dest_zone"]) & (tt_df["travel_s"] > 0)
]

tt_stats = pd.DataFrame([
    {"type":"intra_zone", "mean_s": intra_tt["travel_s"].mean(),
                          "std_s":  intra_tt["travel_s"].std(),
                          "min_s":  intra_tt["travel_s"].min(),
                          "max_s":  intra_tt["travel_s"].max()},
    {"type":"inter_zone", "mean_s": inter_tt["travel_s"].mean(),
                          "std_s":  inter_tt["travel_s"].std(),
                          "min_s":  inter_tt["travel_s"].min(),
                          "max_s":  inter_tt["travel_s"].max()},
])
tt_stats.to_csv(OUT_DIR / "travel_time_stats.csv", index=False)
print("\nTravel time stats (Voronoi-based):")
print(tt_stats.to_string())

# ══════════════════════════════════════════════════════════════════════════════
# Save full stop table with all zone assignments
# ══════════════════════════════════════════════════════════════════════════════
dropoffs.to_csv(OUT_DIR / "stops_partitioned.csv", index=False)

# ══════════════════════════════════════════════════════════════════════════════
# PLOT: all three partitioning methods side-by-side
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
methods = [
    ("voronoi_zone",  "Voronoi (nearest depot)",     "tab10"),
    ("rect_zone",     f"Rectangular Grid {N_ROWS}×{N_COLS}", "Set3"),
    ("native_zone",   "Native zone_id (MIT)",         "tab20"),
]
for ax, (col, title, cmap) in zip(axes, methods):
    zones   = dropoffs[col].unique()
    palette = plt.get_cmap(cmap)(np.linspace(0, 1, len(zones)))
    z2color = dict(zip(zones, palette))
    colors  = dropoffs[col].map(z2color)
    ax.scatter(dropoffs["lng"], dropoffs["lat"], c=colors, s=4, alpha=0.6)
    # Mark depots
    ax.scatter(depots["lng"], depots["lat"], c="red", s=80, marker="*", zorder=5,
               label="Depot")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    patches = [mpatches.Patch(color=c, label=z) for z,c in z2color.items()]
    ax.legend(handles=patches, fontsize=6, loc="upper right",
              ncol=2, framealpha=0.5)

plt.tight_layout()
plt.savefig(OUT_DIR / "partition_comparison.png", dpi=150)
print("\n✓ Plot saved → partition_comparison.png")
print("✓ Partitioning complete.")
