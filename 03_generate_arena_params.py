"""
Step 3: Generate Arena-ready parameter tables from partitioned stops.
Outputs:
  - arena_service_times.csv        → fitted Exponential/Triangular params per zone
  - arena_travel_times.csv         → intra-zone travel delay params per zone
  - arena_arrival_schedule.csv     → route departure times (schedule arrivals)
  - arena_variables_voronoi.csv    → flat variable table to paste into Arena Variable module
  - arena_variables_rect.csv       → same for rectangular grid
"""

import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path

OUT_DIR = Path("arena_inputs")
stops   = pd.read_csv(OUT_DIR / "stops_partitioned.csv")
tt_df   = pd.read_csv(OUT_DIR / "travel_times_flat.csv")
pkgs_df = pd.read_csv(OUT_DIR / "packages_flat.csv")

METHODS = {
    "Voronoi"    : "voronoi_zone",
    "Rectangular": "rect_zone",
}

# ══════════════════════════════════════════════════════════════════════════════
# Helper: fit best Arena distribution to a numeric series
#   Arena natively supports: EXPO, TRIA, NORM, UNIF, GAMM, WEIB, LOGN
# ══════════════════════════════════════════════════════════════════════════════
def fit_distribution(data, name=""):
    data = data.dropna()
    data = data[data > 0]
    if len(data) < 5:
        return {"dist": "TRIA", "p1": 0, "p2": data.mean() if len(data)>0 else 1,
                "p3": data.max() if len(data)>0 else 2, "note":"insufficient data"}
    mu, sigma = data.mean(), data.std()
    cv = sigma / mu if mu > 0 else 0  # coefficient of variation

    # Rule of thumb distribution selection
    if cv < 0.15:
        # Low variance → NORM
        return {"dist":"NORM", "p1":round(mu,2), "p2":round(sigma,2),
                "p3":None, "note":"CV<0.15"}
    elif cv < 0.5:
        # Moderate → GAMM (shape, scale)
        shape = (mu/sigma)**2
        scale = sigma**2/mu
        return {"dist":"GAMM", "p1":round(scale,4), "p2":round(shape,4),
                "p3":None, "note":"0.15≤CV<0.5"}
    elif cv < 1.2:
        # Triangular (min, mode, max)
        lo, mode_, hi = data.quantile(0.05), data.median(), data.quantile(0.95)
        return {"dist":"TRIA", "p1":round(lo,2), "p2":round(mode_,2),
                "p3":round(hi,2), "note":"0.5≤CV<1.2"}
    else:
        # High variance → EXPO
        return {"dist":"EXPO", "p1":round(mu,2), "p2":None,
                "p3":None, "note":"CV≥1.2 → exponential"}

# ══════════════════════════════════════════════════════════════════════════════
# Build per-zone service time params
# ══════════════════════════════════════════════════════════════════════════════
for method_name, zone_col in METHODS.items():
    rows = []
    for zone, grp in stops.groupby(zone_col):
        fit = fit_distribution(grp["total_service_s"] / 60, f"{method_name}/{zone}")
        rows.append({
            "zone"          : zone,
            "method"        : method_name,
            "n_stops"       : len(grp),
            "mean_svc_min"  : round(grp["total_service_s"].mean()/60, 4),
            "std_svc_min"   : round(grp["total_service_s"].std()/60,  4),
            "arena_dist"    : fit["dist"],
            "arena_p1"      : fit["p1"],   # mean for EXPO/NORM; scale for GAMM; min for TRIA
            "arena_p2"      : fit["p2"],   # std for NORM; shape for GAMM; mode for TRIA
            "arena_p3"      : fit["p3"],   # None unless TRIA
            "fit_note"      : fit["note"],
            # Arena expression string (ready to paste)
            "arena_expr"    : (f"{fit['dist']}({fit['p1']})"
                               if fit["dist"]=="EXPO" else
                               f"{fit['dist']}({fit['p1']}, {fit['p2']})"
                               if fit["p3"] is None else
                               f"{fit['dist']}({fit['p1']}, {fit['p2']}, {fit['p3']})"),
        })
    df_out = pd.DataFrame(rows)
    fname  = f"arena_service_{method_name.lower()}.csv"
    df_out.to_csv(OUT_DIR / fname, index=False)
    print(f"\n── Service time params [{method_name}] ──")
    print(df_out[["zone","n_stops","mean_svc_min","arena_dist","arena_expr"]].to_string())

# ══════════════════════════════════════════════════════════════════════════════
# Build per-zone intra-zone travel time params
# ══════════════════════════════════════════════════════════════════════════════
stop_zone = stops.set_index(["route_id","stop_id"])["voronoi_zone"]
tt_df["zone"] = tt_df.apply(
    lambda r: stop_zone.get((r["route_id"], r["origin"]), "Unknown"), axis=1)

tt_rows = []
for zone, grp in tt_df[tt_df["travel_s"]>0].groupby("zone"):
    fit = fit_distribution(grp["travel_s"] / 60, f"TT/{zone}")
    tt_rows.append({
        "zone"         : zone,
        "n_obs"        : len(grp),
        "mean_tt_min"  : round(grp["travel_s"].mean()/60, 4),
        "std_tt_min"   : round(grp["travel_s"].std()/60,  4),
        "arena_dist"   : fit["dist"],
        "arena_p1"     : fit["p1"],
        "arena_p2"     : fit["p2"],
        "arena_p3"     : fit["p3"],
        "arena_expr"   : (f"{fit['dist']}({fit['p1']})"
                          if fit["dist"]=="EXPO" else
                          f"{fit['dist']}({fit['p1']}, {fit['p2']})"
                          if fit["p3"] is None else
                          f"{fit['dist']}({fit['p1']}, {fit['p2']}, {fit['p3']})"),
    })

tt_out = pd.DataFrame(tt_rows)
tt_out.to_csv(OUT_DIR / "arena_travel_voronoi.csv", index=False)
print(f"\n── Travel time params (Voronoi) ──")
print(tt_out[["zone","mean_tt_min","arena_dist","arena_expr"]].to_string())

# ══════════════════════════════════════════════════════════════════════════════
# Build route departure schedule
#   Arena uses a schedule module to control when "trucks" (entities) are created
# ══════════════════════════════════════════════════════════════════════════════
route_meta = stops[stops["stop_type"]=="Station"][
    ["route_id","station_code","departure_utc"]
].drop_duplicates()

# Convert departure_utc (hh:mm:ss) to minutes from midnight
def to_minutes(t):
    try:
        h, m, s = map(int, str(t).split(":"))
        return h*60 + m + s/60
    except:
        return np.nan

route_meta["depart_min"] = route_meta["departure_utc"].apply(to_minutes)
route_meta = route_meta.dropna(subset=["depart_min"])

schedule = (
    route_meta.groupby("station_code")["depart_min"]
    .agg(["count","mean","std","min","max"])
    .reset_index()
)
schedule.columns = ["station","n_routes","mean_depart_min",
                    "std_depart_min","earliest_min","latest_min"]
schedule.to_csv(OUT_DIR / "arena_arrival_schedule.csv", index=False)
print(f"\n── Route departure schedule by station ──")
print(schedule.to_string())

# ══════════════════════════════════════════════════════════════════════════════
# Build flat Arena Variable module table  (for manual import)
# Format: Variable Name | Initial Value | Rows | Columns
# One row per (zone × parameter) combination
# ══════════════════════════════════════════════════════════════════════════════
def make_variable_table(service_csv, travel_csv, method_name):
    svc = pd.read_csv(OUT_DIR / service_csv)
    tt  = pd.read_csv(OUT_DIR / travel_csv)
    rows = []
    for _, r in svc.iterrows():
        z = str(r["zone"]).replace("-","_").replace(".","_")
        rows += [
            {"Variable Name": f"SvcMean_{z}",  "Initial Value": r["arena_p1"],
             "Rows":1,"Columns":1,"Arena Expr":r["arena_expr"]},
        ]
    for _, r in tt.iterrows():
        z = str(r["zone"]).replace("-","_").replace(".","_")
        rows += [
            {"Variable Name": f"TTMean_{z}",   "Initial Value": r["arena_p1"],
             "Rows":1,"Columns":1,"Arena Expr":r["arena_expr"]},
        ]
    pd.DataFrame(rows).to_csv(
        OUT_DIR / f"arena_variables_{method_name.lower()}.csv", index=False)
    print(f"\n✓ Arena variable table saved → arena_variables_{method_name.lower()}.csv")

make_variable_table("arena_service_voronoi.csv",    "arena_travel_voronoi.csv",    "voronoi")
make_variable_table("arena_service_rectangular.csv","arena_travel_voronoi.csv",    "rectangular")

print("\n✓ All Arena parameter files generated.")
