"""
KPI collector.

Converts list[RouteRecord] from one or more replications into:
  - stop-level event log
  - route-level summary
  - zone-level aggregates
  - replication-level summary table
  - grand summary with confidence intervals (across replications)
  - comparison table vs empirical KPIs from Step 4
"""

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from typing import List

from .model import RouteRecord, StopRecord
from .sim_config import CI_LEVEL, SIM_OUT_DIR


# ── Flatten one replication ────────────────────────────────────────────────────

def records_to_dfs(route_records: List[RouteRecord], rep_id: int):
    stop_rows  = []
    route_rows = []

    for rr in route_records:
        route_rows.append({
            "rep_id"      : rep_id,
            "route_id"    : rr.route_id,
            "station_code": rr.station_code,
            "zone"        : rr.zone,
            "depart_min"  : rr.depart_min,
            "start_time"  : rr.start_time,
            "end_time"    : rr.end_time,
            "duration_min": rr.end_time - rr.start_time,
            "n_stops"     : rr.n_stops,
            "n_packages"  : rr.n_packages,
            "n_completed" : len([s for s in rr.stops if s.completed]),
            "completed"   : rr.completed,
        })
        for sr in rr.stops:
            stop_rows.append({
                "rep_id"            : rep_id,
                "route_id"          : sr.route_id,
                "stop_id"           : sr.stop_id,
                "zone"              : sr.zone,
                "n_packages"        : sr.n_packages,
                "depart_min"        : sr.depart_min,
                "arrival_min"       : sr.arrival_min,
                "start_svc_min"     : sr.start_svc,
                "end_svc_min"       : sr.end_svc,
                "travel_min"        : sr.travel_s_sampled / 60,
                "service_min"       : sr.service_s_sampled / 60,
                "queue_wait_min"    : sr.queue_wait_min,
                "cycle_time_min"    : sr.end_svc - sr.arrival_min,
                "completed"         : sr.completed,
            })

    return pd.DataFrame(route_rows), pd.DataFrame(stop_rows)


# ── Zone-level aggregates from one replication ─────────────────────────────────

def zone_kpis(stop_df: pd.DataFrame, rep_id: int) -> pd.DataFrame:
    if stop_df.empty:
        return pd.DataFrame()
    rows = []
    for zone, grp in stop_df.groupby("zone"):
        n_pkg = grp["n_packages"].sum()
        rows.append({
            "rep_id"                    : rep_id,
            "zone"                      : zone,
            "n_stops"                   : len(grp),
            "n_packages"                : n_pkg,
            "pct_completed"             : 100 * grp["completed"].mean(),
            "mean_travel_min"           : grp["travel_min"].mean(),
            "mean_service_min"          : grp["service_min"].mean(),
            "mean_queue_wait_min"       : grp["queue_wait_min"].mean(),
            "mean_cycle_time_min"       : grp["cycle_time_min"].mean(),
            "throughput_pkgs_per_h"     : n_pkg / (grp["service_min"].sum() / 60)
                                          if grp["service_min"].sum() > 0 else np.nan,
        })
    return pd.DataFrame(rows)


# ── Aggregate across replications with CIs ─────────────────────────────────────

def _ci(series: pd.Series, level=CI_LEVEL):
    n   = len(series.dropna())
    mu  = series.mean()
    if n < 2:
        return mu, np.nan, np.nan
    se  = series.sem()
    t   = scipy_stats.t.ppf((1 + level) / 2, df=n - 1)
    return mu, mu - t * se, mu + t * se


def summarise_replications(all_route_dfs: list, all_stop_dfs: list,
                            all_zone_dfs: list) -> dict:
    routes_all = pd.concat(all_route_dfs, ignore_index=True)
    stops_all  = pd.concat(all_stop_dfs,  ignore_index=True)
    zones_all  = pd.concat(all_zone_dfs,  ignore_index=True)

    # ── Replication-level scalar KPIs ─────────────────────────────────────────
    rep_kpis = (
        routes_all.groupby("rep_id")
        .agg(
            n_routes       =("route_id",    "count"),
            pct_routes_done=("completed",   lambda x: 100 * x.mean()),
            mean_route_dur =("duration_min","mean"),
            total_packages =("n_packages",  "sum"),
        )
        .reset_index()
    )
    stop_rep = (
        stops_all.groupby("rep_id")
        .agg(
            mean_travel_min  =("travel_min",    "mean"),
            mean_service_min =("service_min",   "mean"),
            mean_queue_min   =("queue_wait_min","mean"),
            mean_cycle_min   =("cycle_time_min","mean"),
            pct_stops_done   =("completed",     lambda x: 100 * x.mean()),
        )
        .reset_index()
    )
    rep_summary = rep_kpis.merge(stop_rep, on="rep_id")

    # ── Grand summary with CIs ─────────────────────────────────────────────────
    grand = {}
    for col in ["pct_routes_done", "mean_route_dur", "mean_travel_min",
                "mean_service_min", "mean_queue_min", "mean_cycle_min",
                "pct_stops_done"]:
        mu, lo, hi = _ci(rep_summary[col])
        grand[col]             = round(mu, 3)
        grand[f"{col}_ci_lo"]  = round(lo, 3) if not np.isnan(lo) else np.nan
        grand[f"{col}_ci_hi"]  = round(hi, 3) if not np.isnan(hi) else np.nan

    grand_df = pd.DataFrame([grand])

    # ── Zone summary across replications ──────────────────────────────────────
    zone_summary = (
        zones_all.groupby("zone")
        .agg(
            mean_travel_min       =("mean_travel_min",       "mean"),
            mean_service_min      =("mean_service_min",      "mean"),
            mean_queue_min        =("mean_queue_wait_min",   "mean"),
            mean_cycle_min        =("mean_cycle_time_min",   "mean"),
            throughput_pkgs_per_h =("throughput_pkgs_per_h","mean"),
            pct_completed         =("pct_completed",         "mean"),
        )
        .reset_index()
    )

    return {
        "routes_all"   : routes_all,
        "stops_all"    : stops_all,
        "zones_all"    : zones_all,
        "rep_summary"  : rep_summary,
        "grand_summary": grand_df,
        "zone_summary" : zone_summary,
    }


# ── Comparison vs empirical KPIs ───────────────────────────────────────────────

def validation_table(grand_df: pd.DataFrame, empirical_kpis: pd.Series) -> pd.DataFrame:
    """
    Side-by-side comparison of simulated vs empirical global KPIs.
    Maps Step 4 metric names onto simulated equivalents where possible.
    """
    sim = grand_df.iloc[0]
    rows = [
        {
            "metric"       : "mean_service_time_min",
            "empirical"    : empirical_kpis.get("mean_service_time_min", np.nan),
            "simulated"    : sim.get("mean_service_min", np.nan),
            "sim_ci_lo"    : sim.get("mean_service_min_ci_lo", np.nan),
            "sim_ci_hi"    : sim.get("mean_service_min_ci_hi", np.nan),
        },
        {
            "metric"       : "mean_travel_time_min",
            "empirical"    : empirical_kpis.get("mean_travel_time_min", np.nan),
            "simulated"    : sim.get("mean_travel_min", np.nan),
            "sim_ci_lo"    : sim.get("mean_travel_min_ci_lo", np.nan),
            "sim_ci_hi"    : sim.get("mean_travel_min_ci_hi", np.nan),
        },
        {
            "metric"       : "pct_stops_completed",
            "empirical"    : empirical_kpis.get("global_delivery_rate_pct", np.nan),
            "simulated"    : sim.get("pct_stops_done", np.nan),
            "sim_ci_lo"    : sim.get("pct_stops_done_ci_lo", np.nan),
            "sim_ci_hi"    : sim.get("pct_stops_done_ci_hi", np.nan),
        },
    ]
    df = pd.DataFrame(rows)
    df["abs_error"] = (df["simulated"] - df["empirical"]).abs()
    df["pct_error"] = (df["abs_error"] / df["empirical"].abs() * 100).round(2)
    return df.round(4)


# ── Persist all outputs ────────────────────────────────────────────────────────

def save_outputs(results: dict, validation_df: pd.DataFrame):
    results["routes_all"].to_csv(SIM_OUT_DIR / "sim_routes.csv",        index=False)
    results["stops_all"].to_csv(SIM_OUT_DIR  / "sim_stops.csv",         index=False)
    results["zone_summary"].to_csv(SIM_OUT_DIR / "sim_zone_summary.csv",index=False)
    results["rep_summary"].to_csv(SIM_OUT_DIR  / "sim_rep_summary.csv", index=False)
    results["grand_summary"].to_csv(SIM_OUT_DIR/ "sim_grand_summary.csv",index=False)
    validation_df.to_csv(SIM_OUT_DIR / "sim_validation.csv",            index=False)
    print(f"  Outputs written to: {SIM_OUT_DIR}")
