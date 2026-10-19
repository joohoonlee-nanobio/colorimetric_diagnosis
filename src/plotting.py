"""Save calibration and binary-score plots from tabular results.

Plot functions select available score columns, exclude unusable rows, and
write figures to caller-supplied paths. They do not train or change models."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve


def _prepare_path(path: str | Path) -> Path:
    """Create a figure's parent directory and return its output path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _score_column(df: pd.DataFrame, score_col: str | None = None) -> str:
    """Select an available score column using the plotting preference order."""
    if score_col and score_col in df.columns:
        return score_col
    for candidate in ["normalized_score", "ntc_normalized_score", "blue_release_score", "raw_score"]:
        if candidate in df.columns:
            return candidate
    return df.select_dtypes(include="number").columns[0]


def _jitter(n: int) -> np.ndarray:
    """Generate small horizontal offsets so overlapping sample points remain visible."""
    return np.linspace(-0.08, 0.08, n) if n > 1 else np.array([0.0])


def _ordered_concentration_groups(scores_df: pd.DataFrame, score_col: str) -> list[tuple[str, pd.DataFrame]]:
    """Sort calibration groups in the intended concentration order."""
    df = scores_df.copy()
    if "qc_status" in df.columns:
        df = df[df["qc_status"].fillna("").astype(str).str.lower() != "exclude"]
    if "role" in df.columns:
        df = df[df["role"] != "Exclude"]
    df[score_col] = pd.to_numeric(df[score_col], errors="coerce")
    df["concentration_M_numeric"] = pd.to_numeric(df["concentration_M"], errors="coerce")
    df = df[df[score_col].notna()]
    df = df[df["role"].isin(["NTC", "Standard / Calibration", "Strong Positive Control"])]
    if df.empty:
        return []

    groups: list[tuple[str, pd.DataFrame]] = []
    ntc = df[df["role"] == "NTC"]
    if not ntc.empty:
        groups.append(("No target", ntc))

    target_df = df[df["role"].isin(["Standard / Calibration", "Strong Positive Control"])]
    target_df = target_df[target_df["concentration_M_numeric"] > 0]
    for _, group in target_df.sort_values("concentration_M_numeric").groupby("concentration_M_numeric", sort=True):
        label = str(group["concentration_label"].dropna().iloc[0])
        groups.append((label, group))
    return groups


def plot_score_by_concentration(
    scores_df: pd.DataFrame,
    output_path: str | Path,
    score_col: str | None = None,
) -> str | None:
    """Plot per-tube scores grouped by their concentration labels."""
    if scores_df.empty:
        return None
    score_col = _score_column(scores_df, score_col)
    groups = _ordered_concentration_groups(scores_df, score_col)
    if not groups:
        return None

    fig_width = max(7, min(16, 1.1 * len(groups) + 4))
    fig, ax = plt.subplots(figsize=(fig_width, 4.9))
    values = [pd.to_numeric(group[score_col], errors="coerce").dropna().values for _, group in groups]
    labels = [label for label, _ in groups]
    ax.boxplot(values, labels=labels, showfliers=False)
    for idx, vals in enumerate(values, start=1):
        if len(vals):
            ax.scatter(np.full(len(vals), idx) + _jitter(len(vals)), vals, color="#1f77b4", s=38, zorder=3)
    ax.set_ylabel(score_col)
    ax.set_xlabel("Concentration")
    ax.set_title("Score by Concentration")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    output_path = _prepare_path(output_path)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return str(output_path)


def plot_score_vs_log_concentration(
    scores_df: pd.DataFrame,
    output_path: str | Path,
    score_col: str | None = None,
) -> str | None:
    """Plot scores against log-scaled positive calibration concentrations."""
    if scores_df.empty:
        return None
    score_col = _score_column(scores_df, score_col)
    df = scores_df[scores_df["role"].isin(["Standard / Calibration", "Strong Positive Control"])].copy()
    if df.empty:
        return None
    df["concentration_M"] = pd.to_numeric(df["concentration_M"], errors="coerce")
    df[score_col] = pd.to_numeric(df[score_col], errors="coerce")
    df = df[(df["concentration_M"] > 0) & df[score_col].notna()]
    if df.empty:
        return None

    stats = (
        df.groupby("concentration_M", as_index=False)
        .agg(mean_score=(score_col, "mean"), sd_score=(score_col, "std"), n=(score_col, "size"))
        .sort_values("concentration_M")
    )
    stats["sd_score"] = stats["sd_score"].fillna(0.0)

    fig, ax = plt.subplots(figsize=(6.7, 4.9))
    x = np.log10(df["concentration_M"])
    ax.scatter(x, df[score_col], s=46, color="#2878b5", alpha=0.8, label="Individual tubes")
    x_mean = np.log10(stats["concentration_M"])
    ax.errorbar(
        x_mean,
        stats["mean_score"],
        yerr=stats["sd_score"],
        color="#d55e00",
        marker="o",
        linewidth=1.5,
        capsize=4,
        label="Mean +/- SD",
    )
    ax.set_xlabel("log10 concentration (M)")
    ax.set_ylabel(score_col)
    ax.set_title("Score vs Log Concentration")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    output_path = _prepare_path(output_path)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return str(output_path)


def _target_onoff_dataframe(scores_df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    """Keep finite-score rows with usable binary labels for classification plots."""
    df = scores_df.copy()
    if "qc_status" in df.columns:
        df = df[df["qc_status"].fillna("").astype(str).str.lower() != "exclude"]
    if "role" in df.columns:
        df = df[df["role"] != "Exclude"]
    df["target_label"] = pd.to_numeric(df["target_label"], errors="coerce")
    df[score_col] = pd.to_numeric(df[score_col], errors="coerce")
    df = df[df["target_label"].isin([0, 1]) & df[score_col].notna()]
    return df


def plot_target_onoff_score(
    scores_df: pd.DataFrame,
    output_path: str | Path,
    score_col: str | None = None,
) -> str | None:
    """Display score differences between target-off and target-on tubes."""
    if scores_df.empty:
        return None
    score_col = _score_column(scores_df, score_col)
    df = _target_onoff_dataframe(scores_df, score_col)
    if df.empty:
        return None

    groups = [("No target", df[df["target_label"] == 0]), ("Target", df[df["target_label"] == 1])]
    groups = [(label, group) for label, group in groups if not group.empty]
    if not groups:
        return None

    fig, ax = plt.subplots(figsize=(6.3, 4.8))
    values = [group[score_col].values for _, group in groups]
    labels = [label for label, _ in groups]
    ax.boxplot(values, labels=labels, showfliers=False)
    for idx, vals in enumerate(values, start=1):
        if len(vals):
            ax.scatter(np.full(len(vals), idx) + _jitter(len(vals)), vals, color="#1f77b4", s=40, zorder=3)
    ax.set_ylabel(score_col)
    ax.set_xlabel("Target status")
    ax.set_title("Target On/Off Score")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    output_path = _prepare_path(output_path)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return str(output_path)


def plot_target_onoff_score_distribution(
    scores_df: pd.DataFrame,
    output_path: str | Path,
    score_col: str | None = None,
) -> str | None:
    """Plot score distributions for the two target classes."""
    if scores_df.empty:
        return None
    score_col = _score_column(scores_df, score_col)
    df = _target_onoff_dataframe(scores_df, score_col)
    if df.empty:
        return None

    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    for label, group, color in [
        ("No target", df[df["target_label"] == 0], "#4c78a8"),
        ("Target", df[df["target_label"] == 1], "#d55e00"),
    ]:
        if group.empty:
            continue
        ax.hist(group[score_col], bins=min(12, max(3, len(group))), alpha=0.55, label=label, color=color)
    ax.set_xlabel(score_col)
    ax.set_ylabel("Count")
    ax.set_title("Score Distribution by Target Status")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    output_path = _prepare_path(output_path)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return str(output_path)


def plot_target_onoff_roc(
    scores_df: pd.DataFrame,
    output_path: str | Path,
    score_col: str | None = None,
    min_per_class: int = 3,
) -> str | None:
    """Compute and plot the ROC curve when both target classes are represented."""
    if scores_df.empty:
        return None
    score_col = _score_column(scores_df, score_col)
    df = _target_onoff_dataframe(scores_df, score_col)
    counts = df["target_label"].value_counts()
    if counts.get(0, 0) < min_per_class or counts.get(1, 0) < min_per_class:
        return None

    y_true = df["target_label"].astype(int).to_numpy()
    y_score = df[score_col].astype(float).to_numpy()
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.plot(fpr, tpr, color="#2878b5", linewidth=2, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], color="#777777", linestyle="--", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Target On/Off ROC")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    output_path = _prepare_path(output_path)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return str(output_path)


plot_ntc_vs_target_score = plot_target_onoff_score
