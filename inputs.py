"""
Input builder — converts pipeline CSV outputs into simulation-ready structures.

Reads from arena_inputs/ (produced by Steps 1-3) and builds:
  - routes_input  : list of (route_meta, stop_list) fed to model.run_replication()
  - svc_samplers  : {zone -> callable}
  - tt_samplers   : {zone -> callable}
  - zone_resources_cfg : {zone -> capacity | None}
"""

import numpy as np
import pandas as pd

from ..config import OUT_DIR
from .sim_config import ZONE_COL, VEHICLES_PER_ZONE
from .distributions import samplers_from_param_df


def _to_minutes(t: str) -> float:
    """Convert HH:MM:SS string to minutes from midnight."""
    try:
        h, m, s = map(int, str(t).split(":"))
        return h * 60 + m + s / 60
    except Exception:
        return 480.0   # default 08:00 if unparseable


def load_inputs(rng: np.random.Generator) -> dict:
    """
    Load all pipeline outputs and return simulation-ready structures.

    Returns
    -------
    dict with keys:
        routes_input        : list[(route_meta, stop_list)]
        svc_samplers        : dict{zone -> callable}
        tt_samplers         : dict{zone -> callable}
        zone_resources_cfg  : dict{zone -> int|None}
        zones               : list[str]
        empirical_kpis      : pd.Series   (from global_kpis.csv for validation)
    """
    # ── Load CSVs ─────────────────────────────────────────────────────────────
    stops   = pd.read_csv(OUT_DIR / "stops_partitioned.csv")
    pkgs    = pd.read_csv(OUT_DIR / "packages_flat.csv")
    svc_df  = pd.read_csv(OUT_DIR / "arena_service_voronoi.csv")
    tt_df   = pd.read_csv(OUT_DIR / "arena_travel_voronoi.csv")
    kpis    = pd.read_csv(OUT_DIR / "global_kpis.csv", index_col=0, header=0).squeeze()

    # ── Zone sampler lookup tables ────────────────────────────────────────────
    # Rename columns so samplers_from_param_df works for both service & travel
    svc_df_clean = svc_df.rename(columns={
        "arena_dist": "arena_dist", "arena_p1": "arena_p1",
        "arena_p2": "arena_p2",    "arena_p3": "arena_p3"
    })
    tt_df_clean = tt_df.rename(columns={
        "arena_dist": "arena_dist", "arena_p1": "arena_p1",
        "arena_p2": "arena_p2",    "arena_p3": "arena_p3"
    })

    svc_samplers = samplers_from_param_df(svc_df_clean, rng)
    tt_samplers  = samplers_from_param_df(tt_df_clean,  rng)

    zones = list(stops[ZONE_COL].dropna().unique())

    # ── Zone resource config ──────────────────────────────────────────────────
    zone_resources_cfg = {z: VEHICLES_PER_ZONE for z in zones}

    # ── Package counts per stop ───────────────────────────────────────────────
    pkgs_per_stop = (
        pkgs.groupby(["route_id", "stop_id"])
            .size()
            .reset_index(name="n_packages")
    )

    # ── Build routes_input ────────────────────────────────────────────────────
    # One entry per route_id: (route_meta dict, stop_list)
    dropoffs = stops.copy()
    dropoffs = dropoffs.merge(pkgs_per_stop, on=["route_id", "stop_id"], how="left")
    dropoffs["n_packages"] = dropoffs["n_packages"].fillna(1).astype(int)
    dropoffs["depart_min"] = dropoffs["departure_utc"].apply(_to_minutes)

    # For routes with missing zone assignment, fall back to first known zone
    fallback_zone = zones[0] if zones else "Unknown"
    dropoffs[ZONE_COL] = dropoffs[ZONE_COL].fillna(fallback_zone)

    routes_input = []
    for route_id, route_grp in dropoffs.groupby("route_id"):
        # Route-level metadata (use values from first row)
        first = route_grp.iloc[0]
        # Dominant zone for this route
        dominant_zone = route_grp[ZONE_COL].mode().iloc[0]

        route_meta = {
            "route_id"    : route_id,
            "station_code": first["station_code"],
            "zone"        : dominant_zone,
            "depart_min"  : float(first["depart_min"]),
            "n_packages"  : int(route_grp["n_packages"].sum()),
        }

        # Stop list in arbitrary order (actual sequence not in raw data)
        stop_list = [
            {
                "stop_id"   : row["stop_id"],
                "zone"      : row[ZONE_COL],
                "n_packages": int(row["n_packages"]),
            }
            for _, row in route_grp.iterrows()
        ]

        routes_input.append((route_meta, stop_list))

    print(f"  Loaded {len(routes_input)} routes, "
          f"{len(zones)} zones, "
          f"{len(svc_samplers)} service samplers, "
          f"{len(tt_samplers)} travel samplers")

    return {
        "routes_input"      : routes_input,
        "svc_samplers"      : svc_samplers,
        "tt_samplers"       : tt_samplers,
        "zone_resources_cfg": zone_resources_cfg,
        "zones"             : zones,
        "empirical_kpis"    : kpis,
    }
