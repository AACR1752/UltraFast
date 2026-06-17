"""
Step 5 runner — orchestrates N_REPLICATIONS of the SimPy model.

Public entry point: run(dropoffs, pkgs, tt_zoned) -> dict
Mirrors the interface of other pipeline steps.
"""

import time
import numpy as np
import pandas as pd

from .sim_config import (
    N_REPLICATIONS, RANDOM_SEED, SIM_HORIZON_MIN, SIM_OUT_DIR
)
from .inputs   import load_inputs
from .model    import run_replication
from .kpis     import (
    records_to_dfs, zone_kpis,
    summarise_replications, validation_table, save_outputs
)
from .visualise import plot_all


def run(dropoffs: pd.DataFrame = None,
        pkgs: pd.DataFrame     = None,
        tt_zoned: pd.DataFrame = None) -> dict:
    """
    Execute the SimPy simulation pipeline (Step 5).

    DataFrames are optional — if omitted, inputs are loaded directly from
    arena_inputs/ CSVs (useful when running sim standalone after Steps 1-4).

    Parameters
    ----------
    dropoffs  : stops_partitioned DataFrame (from Step 2)
    pkgs      : packages_flat DataFrame     (from Step 1)
    tt_zoned  : travel_times_zoned DataFrame (from Step 2)

    Returns
    -------
    dict with keys: routes_all, stops_all, zone_summary, rep_summary,
                    grand_summary, validation
    """
    t0 = time.perf_counter()
    print(f"\n[Step 5] SimPy simulation  "
          f"({N_REPLICATIONS} replications × {SIM_HORIZON_MIN/60:.0f}h horizon)…")

    # ── Load inputs (uses CSVs from arena_inputs/ regardless of in-memory DFs)
    base_rng = np.random.default_rng(RANDOM_SEED)
    sim_inputs = load_inputs(base_rng)

    routes_input       = sim_inputs["routes_input"]
    zone_resources_cfg = sim_inputs["zone_resources_cfg"]
    empirical_kpis     = sim_inputs["empirical_kpis"]

    # ── Run replications ──────────────────────────────────────────────────────
    all_route_dfs, all_stop_dfs, all_zone_dfs = [], [], []

    for rep in range(N_REPLICATIONS):
        rep_seed = RANDOM_SEED + rep * 1000
        rep_rng  = np.random.default_rng(rep_seed)
        rep_inputs = load_inputs(rep_rng)   # fresh samplers per replication

        print(f"  Replication {rep + 1}/{N_REPLICATIONS}  (seed={rep_seed})", end="", flush=True)
        rep_t = time.perf_counter()

        records = run_replication(
            routes_input       = rep_inputs["routes_input"],
            zone_resources_cfg = zone_resources_cfg,
            svc_samplers       = rep_inputs["svc_samplers"],
            tt_samplers        = rep_inputs["tt_samplers"],
            sim_horizon        = SIM_HORIZON_MIN,
            seed               = rep_seed,
        )

        route_df, stop_df = records_to_dfs(records, rep_id=rep + 1)
        zone_df           = zone_kpis(stop_df, rep_id=rep + 1)

        all_route_dfs.append(route_df)
        all_stop_dfs.append(stop_df)
        all_zone_dfs.append(zone_df)

        n_completed = route_df["completed"].sum()
        print(f"  →  {n_completed}/{len(route_df)} routes completed "
              f"in {time.perf_counter() - rep_t:.1f}s")

    # ── Aggregate results ─────────────────────────────────────────────────────
    results = summarise_replications(all_route_dfs, all_stop_dfs, all_zone_dfs)

    # ── Validation vs empirical ───────────────────────────────────────────────
    val_df = validation_table(results["grand_summary"], empirical_kpis)

    # ── Persist CSVs ──────────────────────────────────────────────────────────
    save_outputs(results, val_df)

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_all(results, val_df)

    elapsed = time.perf_counter() - t0

    # ── Console summary ───────────────────────────────────────────────────────
    gs = results["grand_summary"].iloc[0]
    print("\n  ══ Grand Summary ══")
    print(f"  Routes completed          : {gs.get('pct_routes_done', 'n/a'):.1f}%")
    print(f"  Mean service time (min)   : {gs.get('mean_service_min', 'n/a'):.2f}")
    print(f"  Mean travel time  (min)   : {gs.get('mean_travel_min', 'n/a'):.2f}")
    print(f"  Mean stop cycle   (min)   : {gs.get('mean_cycle_min', 'n/a'):.2f}")
    print(f"  Mean queue wait   (min)   : {gs.get('mean_queue_min', 'n/a'):.2f}")
    print(f"\n  ══ Validation vs Empirical ══")
    print(val_df[["metric", "empirical", "simulated", "pct_error"]].to_string(index=False))
    print(f"\n✓ Step 5 complete in {elapsed:.1f}s  →  {SIM_OUT_DIR}")

    results["validation"] = val_df
    return results
