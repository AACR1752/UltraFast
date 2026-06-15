"""
Step 4: Compute empirical service rates for Arena validation.
Service Rate = deliveries completed per hour per zone.
Also computes throughput, utilization proxy, and on-time delivery rate.
"""

import pandas as pd
import numpy as np
from pathlib import Path

OUT_DIR = Path("arena_inputs")
stops   = pd.read_csv(OUT_DIR / "stops_partitioned.csv")
pkgs_df = pd.read_csv(OUT_DIR / "packages_flat.csv")
tt_df   = pd.read_csv(OUT_DIR / "travel_times_flat.csv")

# ── Merge stop zone into packages ─────────────────────────────────────────────
pkg_zone = stops[["route_id","stop_id","voronoi_zone","rect_zone"]].drop_duplicates()
pkgs_ext = pkgs_df.merge(pkg_zone, on=["route_id","stop_id"], how="left")

# ── Time window adherence (on-time rate) ────────────────────────────────────
# We don't have actual delivery timestamps, so use scan_status as proxy:
# DELIVERED = successful; DELIVERY_ATTEMPTED = failure (attempted but not completed)
def on_time_rate(df):
    total     = len(df)
    delivered = (df["scan_status"] == "DELIVERED").sum()
    return delivered / total if total > 0 else np.nan

# ══════════════════════════════════════════════════════════════════════════════
# Service rate per zone per method
# ══════════════════════════════════════════════════════════════════════════════
def compute_service_rate(df, zone_col, method):
    results = []
    for zone, grp in df.groupby(zone_col):
        # Total service time (hours) consumed across all stops
        total_svc_h   = grp["service_time_s"].sum() / 3600
        n_deliveries  = len(grp)
        n_delivered   = (grp["scan_status"] == "DELIVERED").sum()

        # Service rate: packages delivered per service-hour
        svc_rate_per_h = n_deliveries / total_svc_h if total_svc_h > 0 else np.nan

        # Travel overhead per zone (from travel times)
        # Intra-zone travel time for stops in this zone
        zone_stops  = df[df[zone_col]==zone][["route_id","stop_id"]].drop_duplicates()
        zone_tt     = tt_df.merge(
            zone_stops.rename(columns={"stop_id":"origin"}),
            on=["route_id","origin"], how="inner")
        total_tt_h  = zone_tt["travel_s"].sum() / 3600

        total_op_h  = total_svc_h + total_tt_h
        util_proxy  = total_svc_h / total_op_h if total_op_h > 0 else np.nan

        results.append({
            "method"           : method,
            "zone"             : zone,
            "n_packages"       : n_deliveries,
            "n_delivered"      : int(n_delivered),
            "delivery_rate_pct": round(100 * n_delivered / n_deliveries, 1),
            "total_svc_h"      : round(total_svc_h,  3),
            "total_travel_h"   : round(total_tt_h,   3),
            "service_rate_pkgs_per_h": round(svc_rate_per_h, 2),
            "utilization_proxy": round(util_proxy,  3),
            # Mean time per delivery (min) — key Arena output to match
            "mean_time_per_delivery_min": round(
                (total_svc_h + total_tt_h) / n_deliveries * 60, 2)
                if n_deliveries > 0 else np.nan,
        })
    return pd.DataFrame(results)

v_rates = compute_service_rate(pkgs_ext.dropna(subset=["voronoi_zone"]),
                                "voronoi_zone", "Voronoi")
r_rates = compute_service_rate(pkgs_ext.dropna(subset=["rect_zone"]),
                                "rect_zone",    "Rectangular")

rates = pd.concat([v_rates, r_rates])
rates.to_csv(OUT_DIR / "service_rates.csv", index=False)

print("═══ SERVICE RATES BY ZONE ═══")
print(rates.to_string(index=False))

# ══════════════════════════════════════════════════════════════════════════════
# Global summary (what Arena simulation should reproduce)
# ══════════════════════════════════════════════════════════════════════════════
global_stats = {
    "total_packages"              : len(pkgs_df),
    "total_delivered"             : (pkgs_df["scan_status"]=="DELIVERED").sum(),
    "global_delivery_rate_pct"    : round(100*(pkgs_df["scan_status"]=="DELIVERED").mean(),2),
    "mean_service_time_min"       : round(pkgs_df["service_time_s"].mean()/60, 3),
    "std_service_time_min"        : round(pkgs_df["service_time_s"].std()/60,  3),
    "mean_travel_time_min"        : round(tt_df[tt_df["travel_s"]>0]["travel_s"].mean()/60, 3),
    "global_svc_rate_pkgs_per_h"  : round(
        len(pkgs_df) / (pkgs_df["service_time_s"].sum()/3600), 2),
}
pd.Series(global_stats).to_csv(OUT_DIR / "global_kpis.csv", header=["value"])
print("\n═══ GLOBAL KPIs (Arena Validation Targets) ═══")
for k, v in global_stats.items():
    print(f"  {k}: {v}")

print("\n✓ Service rate computation complete.")
