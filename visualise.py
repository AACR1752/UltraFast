"""
Simulation result visualisations.

Produces:
  sim_zone_throughput.png   — throughput (pkgs/hr) by zone with CI bars
  sim_cycle_time_dist.png   — cycle time distribution across all stops
  sim_travel_vs_service.png — stacked mean travel vs service time per zone
  sim_replication_trace.png — KPI stability trace across replications
  sim_validation.png        — simulated vs empirical KPI comparison

All saved to sim_outputs/.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from .sim_config import SIM_OUT_DIR, CI_LEVEL


PALETTE = plt.rcParams["axes.prop_cycle"].by_key()["color"]


def _savefig(fig, name):
    path = SIM_OUT_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path.name}")


# ── 1. Zone throughput ─────────────────────────────────────────────────────────

def plot_zone_throughput(zones_all: pd.DataFrame):
    grp = zones_all.groupby("zone")["throughput_pkgs_per_h"]
    means = grp.mean().sort_values(ascending=False)
    stds  = grp.std().reindex(means.index).fillna(0)

    fig, ax = plt.subplots(figsize=(max(8, len(means) * 0.9), 5))
    x = np.arange(len(means))
    bars = ax.bar(x, means.values, color=PALETTE[:len(means)],
                  yerr=stds.values, capsize=4, alpha=0.85, edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(means.index, rotation=30, ha="right")
    ax.set_ylabel("Throughput (packages / hour)")
    ax.set_title("Simulated Zone Throughput ± 1 SD across replications")
    ax.yaxis.set_minor_locator(mticker.AutoMinorLocator())
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    _savefig(fig, "sim_zone_throughput.png")


# ── 2. Cycle time distribution ─────────────────────────────────────────────────

def plot_cycle_time_dist(stops_all: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 5))
    data = stops_all["cycle_time_min"].dropna()
    ax.hist(data, bins=60, color=PALETTE[0], alpha=0.75, edgecolor="white")
    ax.axvline(data.mean(), color="red",    linestyle="--", label=f"Mean {data.mean():.1f} min")
    ax.axvline(data.median(), color="orange", linestyle=":",  label=f"Median {data.median():.1f} min")
    ax.set_xlabel("Stop cycle time (minutes)")
    ax.set_ylabel("Frequency")
    ax.set_title("Distribution of stop cycle time (all replications)")
    ax.legend()
    _savefig(fig, "sim_cycle_time_dist.png")


# ── 3. Stacked travel vs service per zone ─────────────────────────────────────

def plot_travel_vs_service(zone_summary: pd.DataFrame):
    df = zone_summary.sort_values("mean_travel_min", ascending=False)
    x  = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(max(8, len(df) * 0.9), 5))
    ax.bar(x, df["mean_travel_min"].values,  label="Travel",  color=PALETTE[0], alpha=0.85)
    ax.bar(x, df["mean_service_min"].values, label="Service", color=PALETTE[1], alpha=0.85,
           bottom=df["mean_travel_min"].values)
    ax.set_xticks(x)
    ax.set_xticklabels(df["zone"].values, rotation=30, ha="right")
    ax.set_ylabel("Minutes per stop")
    ax.set_title("Mean travel vs service time per zone")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    _savefig(fig, "sim_travel_vs_service.png")


# ── 4. Replication stability trace ─────────────────────────────────────────────

def plot_replication_trace(rep_summary: pd.DataFrame):
    metrics = ["mean_service_min", "mean_travel_min", "mean_cycle_min"]
    labels  = ["Service time (min)", "Travel time (min)", "Cycle time (min)"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(14, 4), sharey=False)
    for ax, col, label in zip(axes, metrics, labels):
        vals = rep_summary[col].values
        ax.plot(rep_summary["rep_id"], vals, marker="o", color=PALETTE[0])
        ax.axhline(vals.mean(), color="red", linestyle="--", alpha=0.7, label="Mean")
        ax.set_xlabel("Replication")
        ax.set_title(label)
        ax.legend(fontsize=8)
        ax.grid(linestyle="--", alpha=0.3)
    fig.suptitle("KPI stability across replications", fontsize=12, y=1.02)
    plt.tight_layout()
    _savefig(fig, "sim_replication_trace.png")


# ── 5. Validation: simulated vs empirical ─────────────────────────────────────

def plot_validation(validation_df: pd.DataFrame):
    df = validation_df.dropna(subset=["empirical", "simulated"])
    if df.empty:
        print("  Skipping validation plot (no matching empirical KPIs).")
        return

    x      = np.arange(len(df))
    width  = 0.35
    fig, ax = plt.subplots(figsize=(max(7, len(df) * 1.8), 5))

    ax.bar(x - width/2, df["empirical"].values,  width, label="Empirical",  color=PALETTE[2], alpha=0.85)
    ax.bar(x + width/2, df["simulated"].values,  width, label="Simulated",  color=PALETTE[0], alpha=0.85)

    # CI whiskers on simulated bars
    if "sim_ci_lo" in df.columns and df["sim_ci_lo"].notna().any():
        yerr_lo = (df["simulated"] - df["sim_ci_lo"]).fillna(0).values
        yerr_hi = (df["sim_ci_hi"] - df["simulated"]).fillna(0).values
        ax.errorbar(x + width/2, df["simulated"].values,
                    yerr=[yerr_lo, yerr_hi],
                    fmt="none", color="black", capsize=4)

    ax.set_xticks(x)
    ax.set_xticklabels(df["metric"].values, rotation=15, ha="right")
    ax.set_ylabel("Value")
    ax.set_title(f"Simulated vs Empirical KPIs  ({int(CI_LEVEL*100)}% CI on simulated)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    _savefig(fig, "sim_validation.png")


# ── Master call ────────────────────────────────────────────────────────────────

def plot_all(results: dict, validation_df: pd.DataFrame):
    print("\n  Generating plots…")
    plot_zone_throughput(results["zones_all"])
    plot_cycle_time_dist(results["stops_all"])
    plot_travel_vs_service(results["zone_summary"])
    plot_replication_trace(results["rep_summary"])
    plot_validation(validation_df)
