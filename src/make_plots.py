"""Plots for the UKG teardown, from pipeline outputs in results/."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PLOTS = RESULTS / "plots"
PLOTS.mkdir(exist_ok=True)

summary = json.loads((RESULTS / "summary.json").read_text())
Q = summary["conformal_quantiles"]


def plot_coverage_by_store() -> None:
    cov = pd.read_csv(RESULTS / "coverage_by_store.csv")
    ind = cov[cov.group == "indist"].sort_values("cov90_global")
    held = cov[cov.group == "heldout"].sort_values("store")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2),
                             gridspec_kw={"width_ratios": [2.2, 1]})
    axes[0].bar(range(len(ind)), ind.cov90_global, color="#4C72B0")
    axes[0].axhline(0.90, color="k", ls="--", lw=1, label="nominal 90%")
    axes[0].set_title("In-distribution stores: coverage of 90% intervals\n"
                      "(single pooled conformal quantile)")
    axes[0].set_xlabel("store (sorted)"); axes[0].set_ylabel("coverage")
    axes[0].set_ylim(0.8, 1.0); axes[0].legend()

    x = np.arange(len(held))
    axes[1].bar(x - 0.2, held.cov90_zeroshot, width=0.4, color="#C44E52",
                label="zero-shot")
    axes[1].bar(x + 0.2, held.cov90_recal, width=0.4, color="#55A868",
                label="after 28-day recalibration")
    axes[1].axhline(0.90, color="k", ls="--", lw=1)
    axes[1].set_xticks(x); axes[1].set_xticklabels(held.store)
    axes[1].set_title("Held-out stores (unseen tenants)")
    axes[1].set_xlabel("store"); axes[1].set_ylim(0.8, 1.0); axes[1].legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "coverage_by_store.png", dpi=150)
    plt.close(fig)


def plot_intervals_worst_store() -> None:
    tp = pd.read_csv(RESULTS / "test_predictions.csv", parse_dates=["date"])
    store, fam = 24, "GROCERY I"
    sub = tp[(tp.store_nbr == store) & (tp.family == fam)].sort_values("date")
    q_zs = Q["q_zs"]["0.1"]
    q_rc = Q["q_recal"][str(store)]["0.1"]

    fig, axes = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True)
    for ax, q, title in [
        (axes[0], q_zs, "90% interval, zero-shot (quantile from other tenants)"),
        (axes[1], q_rc, "90% interval, after 28-day per-tenant recalibration"),
    ]:
        lo = np.expm1(np.log1p(sub.pred_unified) - q).clip(lower=0)
        hi = np.expm1(np.log1p(sub.pred_unified) + q)
        ax.fill_between(sub.date, lo, hi, color="#4C72B0", alpha=0.25, label="90% interval")
        ax.plot(sub.date, sub.pred_unified, color="#4C72B0", lw=1.2, label="unified forecast")
        ax.plot(sub.date, sub.sales, color="k", lw=1.2, label="actual sales")
        cov = float(np.mean((sub.sales >= lo) & (sub.sales <= hi)))
        ax.set_title(f"Store {store}, {fam}: {title} (coverage {cov:.0%})")
        ax.set_ylabel("daily sales"); ax.legend(loc="upper left", fontsize=8)
    axes[1].set_xlabel("test window: 2017-06-29 to 2017-08-15")
    fig.tight_layout()
    fig.savefig(PLOTS / "intervals_store24_grocery1.png", dpi=150)
    plt.close(fig)


def plot_point_error_diff() -> None:
    pe = pd.read_csv(RESULTS / "point_errors_by_store.csv").sort_values("rmsle_diff_pct")
    colors = np.where(pe.group == "heldout", "#C44E52", "#4C72B0")
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.bar(range(len(pe)), pe.rmsle_diff_pct, color=colors)
    ax.axhline(0, color="k", lw=1)
    ax.set_title("Unified vs per-store RMSLE, % difference by store "
                 "(negative = unified better; red = held-out tenants)")
    ax.set_xlabel("store (sorted by difference)"); ax.set_ylabel("% RMSLE difference")
    fig.tight_layout()
    fig.savefig(PLOTS / "point_error_diff_by_store.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    plot_coverage_by_store()
    plot_intervals_worst_store()
    plot_point_error_diff()
    print("plots written to", PLOTS)
