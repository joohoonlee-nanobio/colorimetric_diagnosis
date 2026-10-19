"""Compute the legacy same-strip image-score normalization.

Blue-release scores are centered on NTCs, or the strip mean when no NTC exists.
A distinct strong-positive mean supplies the optional scale. Output includes
unclipped scores, clipped display scores, and explicit fallback QC flags."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.metadata_manager import strip_uid_for


def _strip_group_columns(df: pd.DataFrame) -> list[str]:
    """Choose strip_uid for grouping, with legacy identity columns as a fallback."""
    if "strip_uid" in df.columns:
        return ["strip_uid"]
    return [column for column in ["date", "set_id", "strip_id"] if column in df.columns]


def compute_image_scores(
    features_df: pd.DataFrame,
    output_csv: str | Path | None = None,
    clip_range: tuple[float, float] = (-0.5, 1.5),
    selected_strip_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Normalize blue release within each strip and export scores with control-related QC flags."""
    if features_df.empty:
        scores = pd.DataFrame()
        if output_csv is not None:
            Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
            scores.to_csv(output_csv, index=False)
        return scores

    df = features_df.copy()
    if selected_strip_ids is not None:
        selected = {str(value) for value in selected_strip_ids}
        if "strip_uid" in df.columns:
            df = df[df["strip_uid"].astype(str).isin(selected)].copy()
        elif "strip_id" in df.columns:
            if {"date", "set_id", "strip_id"}.issubset(df.columns):
                group_values = df["group_id"] if "group_id" in df.columns else ""
                fallback_uids = [
                    strip_uid_for(date_value, group_id, set_id, strip_id)
                    for date_value, group_id, set_id, strip_id in zip(
                        df["date"],
                        group_values if not isinstance(group_values, str) else [group_values] * len(df),
                        df["set_id"],
                        df["strip_id"],
                    )
                ]
                df = df[pd.Series(fallback_uids, index=df.index).astype(str).isin(selected)].copy()
            else:
                df = df[df["strip_id"].astype(str).isin(selected)].copy()
    if "role" in df.columns:
        df = df[df["role"] != "Exclude"].copy()
    if "qc_status" in df.columns:
        df = df[df["qc_status"].fillna("").astype(str).str.lower() != "exclude"].copy()
    if df.empty:
        scores = pd.DataFrame()
        if output_csv is not None:
            Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
            scores.to_csv(output_csv, index=False)
        return scores
    df["raw_score"] = pd.to_numeric(df["blue_release_score"], errors="coerce")
    df["secondary_raw_score"] = pd.to_numeric(df["bottom_retention_score"], errors="coerce")
    df["ntc_mean_raw_score"] = np.nan
    df["strong_positive_mean_raw_score"] = np.nan
    df["ntc_normalized_score"] = np.nan
    df["normalized_score"] = np.nan
    df["normalized_score_clipped"] = np.nan
    df["score_normalization"] = ""
    df["score_qc_flags"] = ""

    group_cols = _strip_group_columns(df)
    grouped = df.groupby(group_cols, dropna=False) if group_cols else [(None, df)]

    for _, group in grouped:
        idx = group.index
        ntc = group[group["role"] == "NTC"]["raw_score"].dropna()
        strong = group[group["role"] == "Strong Positive Control"]["raw_score"].dropna()
        flags = []

        if ntc.empty:
            ntc_mean = float(group["raw_score"].mean())
            flags.append("no_ntc_using_strip_mean")
        else:
            ntc_mean = float(ntc.mean())

        df.loc[idx, "ntc_mean_raw_score"] = ntc_mean
        df.loc[idx, "ntc_normalized_score"] = group["raw_score"] - ntc_mean

        if not strong.empty and abs(float(strong.mean()) - ntc_mean) > 1e-9:
            strong_mean = float(strong.mean())
            denom = strong_mean - ntc_mean
            df.loc[idx, "strong_positive_mean_raw_score"] = strong_mean
            df.loc[idx, "normalized_score"] = (group["raw_score"] - ntc_mean) / denom
            df.loc[idx, "score_normalization"] = "NTC_and_StrongPositive"
        else:
            if strong.empty:
                flags.append("no_strong_positive_using_ntc_delta")
            else:
                flags.append("strong_positive_equals_ntc_using_ntc_delta")
            df.loc[idx, "normalized_score"] = group["raw_score"] - ntc_mean
            df.loc[idx, "score_normalization"] = "NTC_delta"

        df.loc[idx, "score_qc_flags"] = ";".join(flags) if flags else "ok"

    df["normalized_score_clipped"] = df["normalized_score"].clip(*clip_range)
    score_columns = [
        "sample_id",
        "strip_uid",
        "date",
        "group_id",
        "set_id",
        "strip_id",
        "tube_position",
        "role",
        "concentration_label",
        "concentration_M",
        "target_label",
        "roi_template_id",
        "raw_score",
        "secondary_raw_score",
        "ntc_mean_raw_score",
        "strong_positive_mean_raw_score",
        "ntc_normalized_score",
        "normalized_score",
        "normalized_score_clipped",
        "score_normalization",
        "score_qc_flags",
        "qc_status",
    ]
    score_columns = [column for column in score_columns if column in df.columns]
    scores = df[score_columns].copy()
    if output_csv is not None:
        Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
        scores.to_csv(output_csv, index=False)
    return scores
