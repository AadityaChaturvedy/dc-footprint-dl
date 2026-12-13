"""Publication-ready matplotlib figure generators from saved experiment outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_placebo_and_decomposition(
    dc_total: Sequence[float],
    dc_land: Sequence[float],
    dc_op: Sequence[float],
    wh_op: Sequence[float],
    ctrl_op: Sequence[float],
    out_path: str | Path,
) -> Path:
    """Box/violin comparison of DC decomposition vs warehouse & control placebos."""
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=200)
    groups = [
        ("DC Total\n(obs − pre)", dc_total),
        ("DC Land Conv.\n(curr − pre)", dc_land),
        ("DC Operational\n(obs − curr)", dc_op),
        ("Warehouse\nPlacebo", wh_op),
        ("Matched Ctrl\nPlacebo", ctrl_op),
    ]
    groups = [(lbl, np.asarray(vals, dtype=float)) for lbl, vals in groups if len(vals) > 0]
    labels = [g[0] for g in groups]
    data = [g[1] for g in groups]
    ax.boxplot(data, tick_labels=labels, showfliers=False)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
    ax.set_ylabel("LST Anomaly (°C)")
    ax.set_title("Counterfactual Thermal Decomposition & Placebo Checks")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_mde_curve(mde_rows: list[dict[str, Any]], out_path: str | Path) -> Path:
    """Plot synthetic thermal plume injection detection power vs amplitude by radius."""
    df = pd.DataFrame(mde_rows)
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=200)
    for r, grp in df.groupby("radius_m"):
        grp = grp.sort_values("amplitude_c")
        ax.plot(grp["amplitude_c"], grp["detection_power"], marker="o", label=f"radius = {int(r)} m")
    ax.axhline(0.80, color="gray", linestyle=":", linewidth=1.0, label="80% power")
    ax.set_xlabel("Injected Plume Peak Amplitude (°C)")
    ax.set_ylabel("Detection Power (α = 0.05)")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(frameon=False)
    ax.set_title("Minimum Detectable Operational Heat Plume (Injection Calibration)")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_event_study(ev_results: list[dict[str, Any]], out_path: str | Path) -> Path:
    """Multi-panel dynamic event-study plot across footprint dimensions."""
    valid = [r for r in ev_results if r.get("status") == "success"]
    n = max(1, len(valid))
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 3.8), dpi=200, squeeze=False)
    for idx, res in enumerate(valid):
        ax = axes[0, idx]
        ev = pd.DataFrame(res["event_study"])
        ax.errorbar(
            ev["rel_year"],
            ev["estimate"],
            yerr=1.96 * ev["se_clustered"],
            fmt="o-",
            capsize=3,
        )
        ax.axhline(0.0, color="black", linestyle="--", linewidth=0.8)
        ax.axvline(-0.5, color="red", linestyle=":", linewidth=0.8)
        ax.set_title(res["outcome"])
        ax.set_xlabel("Years relative to commissioning")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
