"""
Distribution sampler.

Translates the fitted distribution parameters produced by generate_arena_params
(EXPO, TRIA, NORM, GAMM) into callable numpy/scipy random samplers.

All values are in MINUTES (parameters are stored in minutes by Step 3).
"""

import numpy as np
from scipy import stats
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class DistParams:
    dist:  str
    p1:    float
    p2:    Optional[float] = None
    p3:    Optional[float] = None


def make_sampler(params: DistParams, rng: np.random.Generator):
    """
    Return a zero-argument callable that draws one non-negative sample.

    Arena → scipy/numpy mapping
    ---------------------------
    EXPO(mean)                → np.random.exponential(mean)
    NORM(mean, std)           → np.random.normal(mean, std)   clipped at 0
    GAMM(scale, shape)        → np.random.gamma(shape, scale) 
    TRIA(lo, mode, hi)        → scipy.stats.triang
    """
    d = params.dist.upper()

    if d == "EXPO":
        def sample():
            return max(0.0, rng.exponential(params.p1))

    elif d == "NORM":
        std = params.p2 if params.p2 and params.p2 > 0 else 1e-6
        def sample():
            return max(0.0, rng.normal(params.p1, std))

    elif d == "GAMM":
        scale, shape = params.p1, params.p2
        if scale is None or shape is None or scale <= 0 or shape <= 0:
            # Degenerate: return the mean
            def sample():
                return max(0.0, params.p1)
        else:
            def sample():
                return max(0.0, rng.gamma(shape=shape, scale=scale))

    elif d == "TRIA":
        lo, mode_, hi = params.p1, params.p2, params.p3
        if hi is None or hi <= lo:
            def sample():
                return max(0.0, params.p1)
        else:
            # scipy triang: c = (mode - lo) / (hi - lo), loc=lo, scale=hi-lo
            span = hi - lo
            c    = (mode_ - lo) / span if span > 0 else 0.5
            rv   = stats.triang(c=c, loc=lo, scale=span)
            def sample():
                return max(0.0, float(rv.rvs(random_state=rng)))
    else:
        # Unknown distribution — return constant mean
        def sample():
            return max(0.0, params.p1)

    return sample


def samplers_from_param_df(df, rng: np.random.Generator) -> dict:
    """
    Build a {zone -> sampler} dict from a service/travel params DataFrame.
    Expected columns: zone, arena_dist, arena_p1, arena_p2, arena_p3
    """
    samplers = {}
    for _, row in df.iterrows():
        params = DistParams(
            dist=row["arena_dist"],
            p1=float(row["arena_p1"]),
            p2=float(row["arena_p2"]) if row.get("arena_p2") is not None and str(row.get("arena_p2")) not in ("", "nan", "None") else None,
            p3=float(row["arena_p3"]) if row.get("arena_p3") is not None and str(row.get("arena_p3")) not in ("", "nan", "None") else None,
        )
        samplers[row["zone"]] = make_sampler(params, rng)
    return samplers
