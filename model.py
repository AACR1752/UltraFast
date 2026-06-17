"""
Core SimPy simulation model for MIT Last Mile delivery.

Simulation logic
----------------
Entity   : DeliveryRoute  — one truck per route
Process  : departure_process  — waits until scheduled departure, then drives
           stop_process        — for each stop: travel → acquire zone resource
                                 → service all packages → release
Resources: one simpy.Resource per zone (capacity = VEHICLES_PER_ZONE or ∞)

All time is in MINUTES.
"""

import simpy
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


# ── Data structures ────────────────────────────────────────────────────────────

@dataclass
class StopRecord:
    route_id:    str
    stop_id:     str
    zone:        str
    n_packages:  int
    depart_min:  float          # scheduled truck departure (minutes from midnight)
    arrival_min: float  = 0.0  # simulated clock time when truck reaches this stop
    start_svc:   float  = 0.0  # clock time service begins (after resource wait)
    end_svc:     float  = 0.0  # clock time service ends
    travel_s_sampled:  float = 0.0
    service_s_sampled: float = 0.0
    queue_wait_min:    float = 0.0
    completed:   bool   = False


@dataclass
class RouteRecord:
    route_id:      str
    station_code:  str
    zone:          str
    depart_min:    float
    n_stops:       int
    n_packages:    int
    start_time:    float = 0.0
    end_time:      float = 0.0
    completed:     bool  = False
    stops:         list  = field(default_factory=list)


# ── SimPy processes ────────────────────────────────────────────────────────────

def route_process(env, route_meta, stop_list, zone_resources,
                  svc_samplers, tt_samplers, results, sim_horizon):
    """
    SimPy generator: models one truck completing its full route.

    Parameters
    ----------
    env            : simpy.Environment
    route_meta     : dict with keys route_id, station_code, zone, depart_min, n_packages
    stop_list      : list of dicts [{stop_id, zone, n_packages}, ...]
                     ordered by sequence (or arbitrary if sequence unknown)
    zone_resources : dict {zone_name -> simpy.Resource}
    svc_samplers   : dict {zone -> callable} returning service time in minutes
    tt_samplers    : dict {zone -> callable} returning travel time in minutes
    results        : list — append RouteRecord here on completion
    sim_horizon    : float — abandon if clock exceeds this
    """
    rr = RouteRecord(
        route_id     = route_meta["route_id"],
        station_code = route_meta["station_code"],
        zone         = route_meta["zone"],
        depart_min   = route_meta["depart_min"],
        n_stops      = len(stop_list),
        n_packages   = route_meta["n_packages"],
    )

    # ── Wait until departure time ───────────────────────────────────────────
    wait = max(0.0, route_meta["depart_min"] - env.now)
    yield env.timeout(wait)

    if env.now > sim_horizon:
        return  # horizon exceeded before departure

    rr.start_time = env.now

    # ── Drive stop-by-stop ──────────────────────────────────────────────────
    for stop in stop_list:
        if env.now > sim_horizon:
            break

        zone = stop["zone"]
        resource = zone_resources.get(zone)

        # Sample travel time to this stop
        tt_sampler = tt_samplers.get(zone) or tt_samplers.get("Unknown")
        travel_min = tt_sampler() if tt_sampler else 2.0   # fallback 2 min
        yield env.timeout(travel_min)

        arrival_min = env.now
        sr = StopRecord(
            route_id   = rr.route_id,
            stop_id    = stop["stop_id"],
            zone       = zone,
            n_packages = stop["n_packages"],
            depart_min = rr.depart_min,
            arrival_min= arrival_min,
            travel_s_sampled = travel_min * 60,
        )

        # ── Acquire zone resource (vehicle slot) ────────────────────────────
        if resource is not None:
            with resource.request() as req:
                yield req
                sr.queue_wait_min = env.now - arrival_min
                sr.start_svc      = env.now

                svc_sampler = svc_samplers.get(zone) or svc_samplers.get("Unknown")
                svc_min = svc_sampler() if svc_sampler else 5.0
                # Scale service time by package count (linear approximation)
                total_svc_min = svc_min * stop["n_packages"]
                sr.service_s_sampled = total_svc_min * 60

                yield env.timeout(total_svc_min)
                sr.end_svc   = env.now
                sr.completed = True
        else:
            # Unbounded resources — no queuing
            sr.queue_wait_min = 0.0
            sr.start_svc      = env.now

            svc_sampler = svc_samplers.get(zone) or svc_samplers.get("Unknown")
            svc_min = svc_sampler() if svc_sampler else 5.0
            total_svc_min = svc_min * stop["n_packages"]
            sr.service_s_sampled = total_svc_min * 60

            yield env.timeout(total_svc_min)
            sr.end_svc   = env.now
            sr.completed = True

        rr.stops.append(sr)

    rr.end_time  = env.now
    rr.completed = len(rr.stops) == rr.n_stops
    results.append(rr)


# ── Simulation runner ──────────────────────────────────────────────────────────

def run_replication(routes_input, zone_resources_cfg,
                    svc_samplers, tt_samplers,
                    sim_horizon, seed):
    """
    Run one replication of the simulation.

    Parameters
    ----------
    routes_input      : list of (route_meta dict, stop_list)
    zone_resources_cfg: dict {zone -> capacity_int | None}
                        None means infinite (no Resource created)
    svc_samplers      : {zone -> sampler callable}
    tt_samplers       : {zone -> sampler callable}
    sim_horizon       : float minutes
    seed              : int

    Returns
    -------
    list[RouteRecord]
    """
    env     = simpy.Environment()
    results = []

    # Build zone resources
    zone_resources = {}
    for zone, cap in zone_resources_cfg.items():
        if cap is not None:
            zone_resources[zone] = simpy.Resource(env, capacity=cap)
        # None → no resource (unbounded); leave out of dict

    # Spawn one process per route
    for route_meta, stop_list in routes_input:
        env.process(
            route_process(env, route_meta, stop_list,
                          zone_resources, svc_samplers, tt_samplers,
                          results, sim_horizon)
        )

    env.run(until=sim_horizon)
    return results
