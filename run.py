#!/usr/bin/env python3
"""
MIT Last Mile → Arena / SimPy Pipeline
=======================================
One-click runner. Place this file next to route_data.json,
package_data.json, and travel_times.json, then run:

    python run.py              # full pipeline (steps 1-5)
    python run.py --steps 5    # SimPy simulation only (needs cached CSVs)
    python run.py --no-sim     # skip simulation (steps 1-4 only)
    python run.py --steps 1 2  # parse + partition only

Steps
-----
  1  Parse raw JSON → flat CSVs
  2  Partition regions (Voronoi / Grid / Native)
  3  Generate Arena-compatible parameter tables
  4  Compute empirical service rates (Arena validation targets)
  5  SimPy discrete-event simulation  ← new

All outputs:
  arena_inputs/    ← Steps 1-4
  sim_outputs/     ← Step 5
"""

import sys
import argparse
import time
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from pipeline import (
    parse_data, partition_regions,
    generate_arena_params, service_rate,
    simpy_sim,
)
from pipeline.config import OUT_DIR
from pipeline.simpy_sim.sim_config import SIM_OUT_DIR


def run_all(steps: list[int]):
    t0 = time.perf_counter()
    print("=" * 60)
    print("  MIT Last Mile Pipeline")
    print(f"  Steps to run: {steps}")
    print(f"  Arena outputs : {OUT_DIR}")
    print(f"  Sim outputs   : {SIM_OUT_DIR}")
    print("=" * 60)

    import pandas as pd
    data = {}

    # ── Step 1: Parse JSON ──────────────────────────────────────────────────
    if 1 in steps:
        data.update(parse_data.run())
    else:
        data["stops_with_service"] = pd.read_csv(OUT_DIR / "stops_with_service.csv")
        data["packages"]           = pd.read_csv(OUT_DIR / "packages_flat.csv")
        data["travel_times"]       = pd.read_csv(OUT_DIR / "travel_times_flat.csv")
        print("[Step 1] Skipped — using cached CSVs.")

    # ── Step 2: Partition regions ───────────────────────────────────────────
    if 2 in steps:
        data.update(partition_regions.run(
            data["stops_with_service"],
            data["travel_times"],
        ))
    else:
        data["dropoffs"]           = pd.read_csv(OUT_DIR / "stops_partitioned.csv")
        data["travel_times_zoned"] = pd.read_csv(OUT_DIR / "travel_times_zoned.csv")
        print("[Step 2] Skipped — using cached CSVs.")

    # ── Step 3: Generate Arena params ───────────────────────────────────────
    if 3 in steps:
        data.update(generate_arena_params.run(
            data["dropoffs"],
            data["travel_times_zoned"],
        ))
    else:
        print("[Step 3] Skipped.")

    # ── Step 4: Service rates ───────────────────────────────────────────────
    if 4 in steps:
        data.update(service_rate.run(
            data["dropoffs"],
            data["packages"],
            data["travel_times"],
        ))
    else:
        print("[Step 4] Skipped.")

    # ── Step 5: SimPy simulation ────────────────────────────────────────────
    if 5 in steps:
        data.update(simpy_sim.run(
            dropoffs=data.get("dropoffs"),
            pkgs    =data.get("packages"),
            tt_zoned=data.get("travel_times_zoned"),
        ))
    else:
        print("[Step 5] Skipped.")

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 60)
    print(f"  Pipeline complete in {elapsed:.1f}s")
    print("=" * 60)
    return data


def _parse_args():
    parser = argparse.ArgumentParser(
        description="MIT Last Mile pipeline runner"
    )
    parser.add_argument(
        "--steps", nargs="+", type=int, choices=[1, 2, 3, 4, 5],
        default=[1, 2, 3, 4, 5],
        help="Steps to run (default: all 1-5)",
    )
    parser.add_argument(
        "--no-sim", action="store_true",
        help="Skip Step 5 (SimPy simulation); equivalent to --steps 1 2 3 4",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    steps = args.steps
    if args.no_sim and 5 in steps:
        steps = [s for s in steps if s != 5]
    run_all(steps=steps)
