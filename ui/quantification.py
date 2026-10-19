"""Measure reviewed masks and classify test samples using the released model.

Feature extraction and control normalization run together for a complete strip.
Classification uses the same saved feature order, imputation values, estimator,
and probability bounds as the original inference implementation.
"""

import pandas as pd
import numpy as np
import streamlit as st

from src.database import save_prediction_result
from ui.controls import normalize_with_assigned_controls, control_assignment_section, control_issue
from src.prediction import load_model_bundle, predict_with_model
from src.inference_validation import measurement_issues, validate_control_measurements
from ui.analysis_state import MASK_SETTINGS, invalidate_strip_analysis
from ui.batch import select_strip_batch
from ui.cache import load_mask_features, load_mask_records, load_mask_scores, load_project_summary
from ui.config import DB_PATH, PROJECT_DATA, REPORT_DIR
from ui.mask_storage import compute_mask_features_and_scores_for_rows
from ui.masking import primary_mask_state, strip_analysis_rows
from ui.metadata import active_model_path


SCORE_LABELS = {
    "valid_liquid_blue_density": "Mean liquid blue-excess intensity",
    "liquid_blue_p90": "Liquid blue-excess intensity (90th percentile)",
    "release_retention_ratio": "Liquid-to-hydrogel blue-excess ratio",
    "combined_liquid_release_score": "Combined normalized dye-release score",
}


def current_analysis_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Join only complete, current results to current sample metadata."""
    table = rows.copy()
    for saved, status in [(load_mask_features(DB_PATH), "feature_status"), (load_mask_scores(DB_PATH), "score_status")]:
        if saved.empty:
            return pd.DataFrame()
        saved = saved[saved[status].fillna("computed").eq("computed")]
        if not set(rows["sample_id"]) <= set(saved["sample_id"]):
            return pd.DataFrame()
        columns = [column for column in saved if column == "sample_id" or column not in table]
        table = table.merge(saved[columns], on="sample_id", how="inner", validate="one_to_one")
    return normalize_with_assigned_controls(table)


def classify_samples(table: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Apply the pretrained logistic regression only to test-sample rows."""
    if control_issue(table):
        raise ValueError(control_issue(table))
    clinical = table[table["role"].eq("Clinical Sample")].copy()
    if clinical.empty:
        return pd.DataFrame()
    if "logistic_regression" not in bundle.get("models", {}):
        raise ValueError("The active bundle does not contain the released logistic regression classifier.")
    issues = measurement_issues(table, bundle["feature_columns"])
    validate_control_measurements(table, issues)
    eligible = clinical[issues.loc[clinical.index].eq("")]
    predictions = predict_with_model(eligible, bundle, prediction_mode="logistic_regression")
    predictions = predictions.reindex(clinical.index)
    for column in ["sample_id", "tube_position", "sample_name"]:
        if column in clinical:
            predictions[column] = clinical[column]
    for column in ["positive_probability", "final_call"]:
        if column not in predictions:
            predictions[column] = np.nan if column == "positive_probability" else "Invalid"
    predictions.loc[issues.loc[clinical.index].ne(""), "final_call"] = "Invalid"
    predictions["inference_issue"] = issues.loc[clinical.index]
    return predictions


def analysis_readiness(strip: dict, records: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Require complete crops, reviewed primary masks, and both eligible same-strip controls."""
    _, rows = strip_analysis_rows(strip)
    if rows.empty:
        return rows, "Save crops and assign sample roles first."
    states = rows["sample_id"].map(lambda sample_id: primary_mask_state(records, str(sample_id)))
    rows = rows[~states.eq("Excluded")].copy()
    states = states[~states.eq("Excluded")]
    issue = control_issue(rows)
    if issue:
        return rows, issue
    if not states.eq("Reviewed").all():
        return rows, "Complete segmentation and mask verification."
    return rows, ""


def attach_predictions(table: pd.DataFrame, bundle: dict | None) -> pd.DataFrame:
    """Attach only test-sample predictions and report the number of imputed model inputs."""
    if bundle is None:
        return table
    predictions = classify_samples(table, bundle)
    if predictions.empty:
        return table
    columns = ["sample_id", "positive_probability", "final_call", "inference_issue"]
    output = table.merge(predictions[columns], on="sample_id", how="left", validate="one_to_one")
    clinical = output["role"].eq("Clinical Sample")
    missing = output.reindex(columns=bundle["feature_columns"]).apply(pd.to_numeric, errors="coerce").isna().sum(axis=1)
    output["imputed_feature_count"] = missing.where(clinical)
    return output


def calculate_strip_batch(strips: pd.DataFrame, bundle: dict | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate each ready strip independently and persist per-strip and combined result tables."""
    records = load_mask_records(DB_PATH)
    active = load_project_summary(DB_PATH, PROJECT_DATA).get("active_model") or {}
    summaries, tables = [], []
    for _, strip in strips.iterrows():
        uid = str(strip["strip_uid"])
        invalidate_strip_analysis(uid)
        rows, issue = analysis_readiness(strip.to_dict(), records)
        if issue:
            summaries.append({"Strip": strip["label"], "Status": "Blocked: " + issue})
            continue
        try:
            summary = compute_mask_features_and_scores_for_rows(rows, **MASK_SETTINGS, write_scores=True)
            table = current_analysis_table(rows)
            if table.empty or summary["computed"] != len(rows):
                raise ValueError("Some tube features could not be calculated; previous results were invalidated.")
            table = attach_predictions(table, bundle)
            table.to_csv(REPORT_DIR / f"{uid}_results.csv", index=False)
            if "positive_probability" in table:
                for _, prediction in table[table["role"].eq("Clinical Sample")].iterrows():
                    if not np.isfinite(prediction.get("positive_probability", np.nan)):
                        continue
                    save_prediction_result(
                        DB_PATH, model_id=active.get("model_id"), sample_id=str(prediction["sample_id"]),
                        strip_uid=uid, strip_id=str(strip["strip_id"]),
                        normalized_score=prediction.get("normalized_score"),
                        positive_probability=prediction.get("positive_probability"),
                        final_call=prediction.get("final_call", ""), qc_status=prediction.get("qc_status", ""),
                    )
            tables.append(table)
            status = f"Calculated {len(table)} tubes" if bundle is not None else f"Calculated {len(table)} tubes; classifier unavailable"
            summaries.append({"Strip": strip["label"], "Status": status})
        except Exception as exc:
            invalidate_strip_analysis(uid)
            summaries.append({"Strip": strip["label"], "Status": f"Failed: {exc}"})
    combined = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    # Always replace the batch export so a failed run cannot leave an old batch presented as current.
    combined.to_csv(REPORT_DIR / "batch_results.csv", index=False)
    return combined, pd.DataFrame(summaries)


def page_quantitative_analysis() -> None:
    """Assign controls, inspect batch readiness, and calculate/export selected strips together."""
    st.header("Quantitative Analysis")
    st.caption("Each clinical tube receives its own LR-predicted positive probability. "
               "Tube interpretations are not specimen diagnoses. Average three replicate probabilities separately.")
    strips = select_strip_batch()
    if strips.empty:
        return
    control_assignment_section(strips)
    records = load_mask_records(DB_PATH)
    ready, status_rows = [], []
    for _, strip in strips.iterrows():
        rows, issue = analysis_readiness(strip.to_dict(), records)
        status_rows.append({
            "Strip": strip["label"],
            "NTC positions": ", ".join(rows.loc[rows["role"].eq("NTC"), "tube_position"].astype(str)) if not rows.empty else "",
            "Positive-control positions": ", ".join(rows.loc[rows["role"].eq("Strong Positive Control"), "tube_position"].astype(str)) if not rows.empty else "",
            "Status": issue or "Ready",
        })
        if not issue:
            ready.append((strip.to_dict(), rows))
    st.subheader("Batch readiness")
    st.dataframe(pd.DataFrame(status_rows), hide_index=True, width="stretch")
    st.caption("Both control types must be assigned, non-excluded, and reviewed. Blocked strips are skipped; controls are never pooled across strips.")
    bundle = None
    model_path = active_model_path()
    if model_path.is_file():
        try:
            bundle = load_model_bundle(model_path)
        except Exception as exc:
            st.error(f"Classifier could not be loaded: {exc}")
    if bundle is None:
        st.warning("The pretrained classifier is unavailable; only quantitative measurements can be exported.")
    else:
        lower = float(bundle.get("lower_probability_threshold", 0.4))
        upper = float(bundle.get("upper_probability_threshold", 0.6))
        st.caption(f"Tube interpretation: Negative < {lower:g}; Indeterminate {lower:g}–{upper:g} inclusive; Positive > {upper:g}.")
    with st.expander("Analysis parameters and definitions"):
        st.json(MASK_SETTINGS)
        st.markdown(
            "Blue-excess intensity is `max(0, B − (R + G)/2)` in image digital units. "
            "Control normalization uses `(sample − mean NTC)/(mean positive control − mean NTC)` per feature. "
            "An individual zero control contrast retains the existing NTC-centered fallback; unavailable required control measurements block inference. "
            "The classifier combines raw and normalized features; assigning controls does not force a particular class."
        )
    if st.button("Calculate selected strips", type="primary", disabled=not ready):
        with st.spinner("Calculating selected strips..."):
            _, summary = calculate_strip_batch(strips, bundle)
        st.dataframe(summary, hide_index=True, width="stretch")
    tables = []
    for strip, rows in ready:
        table = current_analysis_table(rows)
        if not table.empty:
            try:
                tables.append(attach_predictions(table, bundle))
            except Exception as exc:
                st.error(f"{strip['label']}: classification failed: {exc}")
    if not tables:
        st.info("Save control assignments, complete mask verification, then calculate the selected strips.")
        return
    table = pd.concat(tables, ignore_index=True)
    st.subheader("Batch results")
    columns = [column for column in [
        "strip_id", "tube_position", "sample_name", "role", *SCORE_LABELS,
        "positive_probability", "final_call", "inference_issue", "normalization_fallback_features", "imputed_feature_count", "qc_status", "mask_qc_flags",
    ] if column in table]
    labels = {**SCORE_LABELS, "strip_id": "Strip", "tube_position": "Tube position", "sample_name": "Sample identifier",
              "role": "Assay role", "positive_probability": "Tube LR positive probability", "final_call": "Tube interpretation",
              "inference_issue": "Inference failure reason", "normalization_fallback_features": "NTC-centered components",
              "imputed_feature_count": "Imputed model inputs", "qc_status": "Quality control", "mask_qc_flags": "Segmentation QC flags"}
    st.dataframe(table[columns].rename(columns=labels), hide_index=True, width="stretch")
    st.download_button("Download batch results (CSV)", table.to_csv(index=False).encode("utf-8"),
                       file_name="batch_results.csv", mime="text/csv")
    with st.expander("Per-strip signal measurements"):
        plot_ids = list(table["strip_uid"].unique())
        label_map = dict(zip(strips["strip_uid"], strips["label"]))
        uid = st.selectbox("Strip to plot", plot_ids, format_func=label_map.get)
        metric = st.selectbox("Signal measurement", list(SCORE_LABELS), format_func=SCORE_LABELS.get)
        st.bar_chart(table[table["strip_uid"].eq(uid)].set_index("tube_position")[[metric]].rename(columns=SCORE_LABELS))
    with st.expander("Complete feature table"):
        st.dataframe(table, hide_index=True, width="stretch")
