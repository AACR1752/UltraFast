"""
SimPy simulation configuration.
All time units are MINUTES throughout the simulation.
"""

from pathlib import Path
from ..config import OUT_DIR

# ── Output directory for simulation results ─────────────────────────────────
SIM_OUT_DIR = OUT_DIR.parent / "sim_outputs"
SIM_OUT_DIR.mkdir(exist_ok=True)

# ── Simulation control ───────────────────────────────────────────────────────
SIM_HORIZON_MIN   = 16 * 60   # 16-hour operating window (minutes)
N_REPLICATIONS    = 10        # independent runs for confidence intervals
RANDOM_SEED       = 42        # base seed; each replication offsets by rep index

# ── Zone partitioning method used to drive the simulation ───────────────────
# Must match a column in stops_partitioned.csv: "voronoi_zone" or "rect_zone"
ZONE_COL          = "voronoi_zone"

# ── Vehicle / resource model ─────────────────────────────────────────────────
# Number of delivery vehicles available per zone (depot capacity).
# Set to None to use one vehicle per route (unbounded concurrent routes).
VEHICLES_PER_ZONE = None      # None = one truck per route (realistic)

# ── Failed-delivery handling ─────────────────────────────────────────────────
# Probability that a stop requires a re-attempt (uniform over stops).
# Set to 0.0 to disable reattempts entirely.
REATTEMPT_PROB    = 0.0       # empirical rate comes from scan_status; 0 = use data

# ── Time-window penalty (minutes added to sim time on late arrival) ──────────
# Set to 0.0 to disable.
LATE_PENALTY_MIN  = 0.0

# ── Confidence interval level ────────────────────────────────────────────────
CI_LEVEL          = 0.95
