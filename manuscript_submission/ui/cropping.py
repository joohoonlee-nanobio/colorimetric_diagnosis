"""Present color correction and tube-crop review controls.

The UI combines automatic or learned proposals with manual rectangle review,
then saves crops and metadata for the downstream mask workflow."""

from __future__ import annotations

from PIL import Image
from pathlib import Path
from src.crop_tubes import crop_all_tubes
from src.image_io import read_rgb
from src.metadata_manager import (
    CROP_METADATA_COLUMNS,
    date_token,
    normalize_group_id,
    strip_uid_for,
)
from src.roi_manager import rect_from_canvas_json
from src.tube_detection import boxes_to_dataframe, draw_tube_overlay
from ui.cache import load_crop_model_table
from ui.canvas import st_canvas
from ui.config import CROPS_DIR, COLOR_CORRECTION_PATH
from ui.correction import (
    apply_manual_channel_correction,
    apply_manual_color_correction_to_strip,
    color_correction_warnings,
    draw_reference_roi_overlay,
    reference_roi_payload,
    roi_pixels_to_fraction,
    roi_rgb_stats,
    use_raw_image_for_strip,
    saved_correction_target,
)
from ui.metadata import crop_rows_for_strip, has_valid_crop_boxes, image_path_from_crop_rows, inferred_tube_count, is_existing_path, overlay_image_path, save_initial_manifest_from_crops, select_registered_strip, upsert_crop_metadata
import pandas as pd
import streamlit as st


def prepare_registered_strip(selected: dict | None = None) -> dict | None:
    """Use one strip selection for correction, crop review, and sample assignment."""
    selected = selected or select_registered_strip()
    if not selected:
        return None
    identity = {key: selected[key] for key in ("set_id", "strip_id", "group_id", "strip_uid")}
    identity["date_value"] = selected["date"]
    with st.expander("Reference color correction (optional)"):
        color_brightness_correction_section(
            **identity, crop_rows=crop_rows_for_strip(strip_uid=selected["strip_uid"]),
        )
    tube_crop_review_section(**identity, crop_rows=crop_rows_for_strip(strip_uid=selected["strip_uid"]))
    return selected


def prepare_strip_batch(strips: pd.DataFrame, *, replace_existing: bool = False) -> pd.DataFrame:
    """Localize and save all selected strips, preserving existing crops unless replacement is requested."""
    from src.crop_model import predict_crop_boxes
    from ui.analysis_state import invalidate_strip_analysis
    models = load_crop_model_table()
    results = []
    for strip in strips.itertuples():
        uid = str(strip.strip_uid)
        try:
            rows = crop_rows_for_strip(strip_uid=uid)
            if not replace_existing and rows["crop_image_path"].map(is_existing_path).all():
                results.append({"Strip": strip.label, "Status": "Existing crops preserved"})
                continue
            if models.empty:
                raise ValueError("The pretrained localization model is unavailable.")
            image = image_path_from_crop_rows(rows)
            if image is None:
                raise ValueError("The strip image is missing.")
            count = inferred_tube_count(rows)
            boxes = boxes_to_dataframe(predict_crop_boxes(image, models.iloc[0]["model_path"], expected_count=count))
            if len(boxes) != count:
                raise ValueError(f"Expected {count} tubes; found {len(boxes)}.")
            for column in CROP_METADATA_COLUMNS:
                if column not in boxes:
                    boxes[column] = rows.iloc[0].get(column, "")
            invalidate_strip_analysis(uid, invalidate_masks=True)
            cropped = crop_all_tubes(
                image, boxes, CROPS_DIR, date_token(strip.date), str(strip.set_id), str(strip.strip_id),
                group_id=str(strip.group_id), strip_uid=uid, margin_px=8, target_size=(256, 512),
            )
            upsert_crop_metadata(cropped[CROP_METADATA_COLUMNS])
            save_initial_manifest_from_crops(cropped[CROP_METADATA_COLUMNS])
            draw_tube_overlay(image, cropped.to_dict("records"), overlay_image_path(strip.date, strip.group_id, strip.set_id, strip.strip_id, uid))
            results.append({"Strip": strip.label, "Status": f"Prepared {len(cropped)} tube crops"})
        except Exception as exc:
            results.append({"Strip": strip.label, "Status": f"Failed: {exc}"})
    return pd.DataFrame(results)


def batch_preparation_section(strips: pd.DataFrame) -> None:
    """Run automatic preprocessing on a selection; retain individual image/crop review below."""
    st.caption("Batch preparation uses each strip's current raw or corrected image, registered tube count, an 8-pixel margin, and 256 × 512-pixel crops. Review individual crops below before segmentation.")
    replace = st.checkbox("Replace existing crops in the selected strips", value=False)
    if st.button("Prepare selected strips", type="primary"):
        with st.spinner("Preparing selected strip images..."):
            result = prepare_strip_batch(strips, replace_existing=replace)
        st.dataframe(result, hide_index=True, width="stretch")


def color_brightness_correction_section(
    date_value: str,
    set_id: str,
    strip_id: str,
    crop_rows: pd.DataFrame,
    group_id: str = "",
    strip_uid: str = "",
) -> None:
    """Preview reference-based channel gains and save the selected raw or corrected image choice."""
    st.subheader("Color Correction")
    st.caption(
        "Optional manual per-channel correction from a selected reference ROI. "
        "Raw images are preserved; corrected images are saved separately and used by the tube cropping step below."
    )
    if crop_rows.empty:
        st.info("Register the strip before applying color correction.")
        return
    first = crop_rows.iloc[0]
    group_id = normalize_group_id(first.get("group_id", group_id))
    strip_uid = str(first.get("strip_uid", strip_uid) or "").strip() or strip_uid_for(date_value, group_id, set_id, strip_id)

    raw_path = Path(str(crop_rows.iloc[0].get("raw_image_path", "")))
    current_path = image_path_from_crop_rows(crop_rows)
    if not raw_path.exists() or current_path is None:
        st.warning("Raw/current strip image is missing.")
        return

    current_cols = st.columns(2)
    with current_cols[0]:
        st.image(str(current_path), caption="Current downstream strip image", width="stretch")
    with current_cols[1]:
        st.image(str(raw_path), caption="Original raw strip image", width="stretch")

    raw_rgb = read_rgb(raw_path)
    image_h, image_w = raw_rgb.shape[:2]
    canvas_width = min(900, image_w)
    canvas_height = max(1, int(round(image_h * canvas_width / max(image_w, 1))))
    canvas_image = Image.fromarray(raw_rgb).resize((canvas_width, canvas_height))

    st.write("Draw one rectangle on the raw image for the reference ROI.")
    canvas_result = st_canvas(
        fill_color="rgba(255, 80, 80, 0.08)",
        stroke_width=2,
        stroke_color="#ff5050",
        background_image=canvas_image,
        update_streamlit=True,
        height=canvas_height,
        width=canvas_width,
        drawing_mode="rect",
        key=f"manual_color_canvas_{strip_uid}",
    )
    drawn_roi = rect_from_canvas_json(canvas_result.json_data, canvas_width, canvas_height)

    with st.expander("Numeric ROI fallback"):
        use_numeric_roi = st.checkbox("Use numeric x/y/w/h instead of drawn rectangle", key=f"use_numeric_color_roi_{strip_uid}")
        numeric_cols = st.columns(4)
        numeric_x = numeric_cols[0].number_input("x", min_value=0, max_value=max(0, image_w - 1), value=0, step=1, key=f"color_roi_x_{strip_uid}")
        numeric_y = numeric_cols[1].number_input("y", min_value=0, max_value=max(0, image_h - 1), value=0, step=1, key=f"color_roi_y_{strip_uid}")
        numeric_w = numeric_cols[2].number_input("w", min_value=1, max_value=image_w, value=min(100, image_w), step=1, key=f"color_roi_w_{strip_uid}")
        numeric_h = numeric_cols[3].number_input("h", min_value=1, max_value=image_h, value=min(100, image_h), step=1, key=f"color_roi_h_{strip_uid}")

    if use_numeric_roi:
        roi_frac = roi_pixels_to_fraction(int(numeric_x), int(numeric_y), int(numeric_w), int(numeric_h), raw_rgb.shape[:2])
    else:
        roi_frac = drawn_roi

    saved_target = (128, 128, 128)
    if COLOR_CORRECTION_PATH.is_file():
        corrections = pd.read_csv(COLOR_CORRECTION_PATH)
        try:
            saved_target = saved_correction_target(corrections, strip_uid, date_value, group_id, set_id, strip_id)
        except (ValueError, TypeError, KeyError) as exc:
            st.error(f"Saved correction settings cannot be resolved: {exc}")
            return
    target_cols = st.columns(3)
    signature = "_".join(map(str, saved_target))
    target_r = target_cols[0].number_input("Target R", min_value=0, max_value=255, value=saved_target[0], step=1, key=f"manual_target_r_{strip_uid}_{signature}")
    target_g = target_cols[1].number_input("Target G", min_value=0, max_value=255, value=saved_target[1], step=1, key=f"manual_target_g_{strip_uid}_{signature}")
    target_b = target_cols[2].number_input("Target B", min_value=0, max_value=255, value=saved_target[2], step=1, key=f"manual_target_b_{strip_uid}_{signature}")
    target_rgb = (int(target_r), int(target_g), int(target_b))

    preview_payload = None
    if roi_frac is None:
        st.info("Draw a reference rectangle, or enable numeric ROI fallback.")
    else:
        before_stats = roi_rgb_stats(raw_rgb, roi_frac)
        corrected_preview, gains = apply_manual_channel_correction(raw_rgb, before_stats["mean"], target_rgb)
        after_stats = roi_rgb_stats(corrected_preview, roi_frac)
        preview_payload = {
            "before_stats": before_stats,
            "after_stats": after_stats,
            "corrected_preview": corrected_preview,
            "gains": gains,
        }
        roi_payload = reference_roi_payload(roi_frac, raw_rgb.shape[:2])
        st.write(f"Reference ROI: `{roi_payload}`")

        metric_cols = st.columns(4)
        metric_cols[0].metric("Measured mean R", f"{before_stats['mean'][0]:.1f}")
        metric_cols[1].metric("Measured mean G", f"{before_stats['mean'][1]:.1f}")
        metric_cols[2].metric("Measured mean B", f"{before_stats['mean'][2]:.1f}")
        metric_cols[3].metric("Mean RGB", f"[{before_stats['mean'][0]:.1f}, {before_stats['mean'][1]:.1f}, {before_stats['mean'][2]:.1f}]")
        std_cols = st.columns(3)
        std_cols[0].metric("ROI std R", f"{before_stats['std'][0]:.1f}")
        std_cols[1].metric("ROI std G", f"{before_stats['std'][1]:.1f}")
        std_cols[2].metric("ROI std B", f"{before_stats['std'][2]:.1f}")

        for warning in color_correction_warnings(before_stats, gains):
            st.warning(warning)

        st.write(f"Target RGB: `{list(target_rgb)}`")
        st.write(f"Channel gains: `[{gains[0]:.3f}, {gains[1]:.3f}, {gains[2]:.3f}]`")
        st.write(
            "Measured RGB after preview correction: "
            f"`[{after_stats['mean'][0]:.1f}, {after_stats['mean'][1]:.1f}, {after_stats['mean'][2]:.1f}]`"
        )

        preview_cols = st.columns(2)
        with preview_cols[0]:
            st.image(draw_reference_roi_overlay(raw_rgb, roi_frac), caption="Raw image with reference ROI", width="stretch")
        with preview_cols[1]:
            st.image(draw_reference_roi_overlay(corrected_preview, roi_frac), caption="Corrected preview with reference ROI", width="stretch")

    button_cols = st.columns(2)
    apply_disabled = roi_frac is None
    if button_cols[0].button("Apply correction to this strip", type="primary", disabled=apply_disabled):
        _, warnings = apply_manual_color_correction_to_strip(
            date_value,
            set_id,
            strip_id,
            roi_frac,
            target_rgb,
            group_id=group_id,
            strip_uid=strip_uid,
        )
        st.success("Manual color correction saved. Use Tube Cropping below to detect/review boxes and save fixed-size crops.")
        for warning in warnings:
            st.warning(warning)
        st.rerun()
    if button_cols[1].button("Use raw image without correction"):
        use_raw_image_for_strip(
            date_value,
            set_id,
            strip_id,
            correction_mode="use_raw_without_correction",
            group_id=group_id,
            strip_uid=strip_uid,
        )
        st.success("Raw image selected for downstream analysis. Use Tube Cropping below to detect/review boxes and save fixed-size crops.")
        st.rerun()

def tube_crop_review_section(
    date_value: str,
    set_id: str,
    strip_id: str,
    crop_rows: pd.DataFrame,
    group_id: str = "",
    strip_uid: str = "",
) -> None:
    """Propose tube boxes, accept manual edits, and save reviewed crops plus metadata."""
    st.subheader("Tube localization and cropping")
    st.caption(
        "Tube boxes are detected on the current downstream strip image. Saved tube crops are resized to a fixed "
        "256 x 512 px size so later mask generation and feature extraction use consistent geometry."
    )
    image_path = image_path_from_crop_rows(crop_rows)
    if crop_rows.empty or image_path is None:
        st.info("Register the strip and choose raw/corrected image before tube cropping.")
        return

    first = crop_rows.iloc[0]
    group_id = normalize_group_id(first.get("group_id", group_id))
    strip_uid = str(first.get("strip_uid", strip_uid) or "").strip() or strip_uid_for(date_value, group_id, set_id, strip_id)
    with Image.open(image_path) as strip_image:
        image_w, image_h = strip_image.size

    initial_tube_count = inferred_tube_count(crop_rows)
    expected_count = int(
        st.number_input(
            "Tubes in image",
            min_value=1,
            max_value=24,
            value=initial_tube_count,
            step=1,
            key=f"tube_crop_expected_count_{strip_uid}",
            help="Set this to the actual number of tubes visible in the strip image before detection or ML crop prediction.",
        )
    )

    st.caption("The pretrained localization model proposes tube boundaries for visual verification.")
    from src.crop_model import predict_crop_boxes

    crop_models = load_crop_model_table()
    if crop_models.empty:
        st.info("The pretrained localization model is unavailable. Restore the released model files to propose tube boundaries.")
    else:
        def safe_model_float(value, fallback: float) -> float:
            try:
                if pd.isna(value):
                    return fallback
                return float(value)
            except (TypeError, ValueError):
                return fallback

        selected_crop_model = crop_models.iloc[0]
        st.caption(f"Localization model: {selected_crop_model.get('model_id', '')}")
        if has_valid_crop_boxes(crop_rows, expected_count=expected_count):
            suggested_w = int(pd.to_numeric(crop_rows["w"], errors="coerce").dropna().median())
            suggested_h = int(pd.to_numeric(crop_rows["h"], errors="coerce").dropna().median())
        else:
            suggested_w = int(round(safe_model_float(selected_crop_model.get("median_width_px"), image_w * 0.09)))
            suggested_h = int(round(safe_model_float(selected_crop_model.get("median_height_px"), image_h * 0.82)))
        suggested_w = max(8, min(suggested_w, image_w))
        suggested_h = max(16, min(suggested_h, image_h))
        size_cols = st.columns(3)
        fixed_crop_w = size_cols[0].number_input(
            "Rectangle width on strip image (px)",
            min_value=8,
            max_value=image_w,
            value=suggested_w,
            step=1,
            key=f"crop_model_width_{strip_uid}",
        )
        fixed_crop_h = size_cols[1].number_input(
            "Rectangle height on strip image (px)",
            min_value=16,
            max_value=image_h,
            value=suggested_h,
            step=1,
            key=f"crop_model_height_{strip_uid}",
        )
        size_cols[2].caption(
            f"All {expected_count} predicted boxes use this same rectangle size. Choose the tightest size that contains each tube."
        )
        if st.button("Estimate tube boundaries", type="primary", key=f"predict_crop_boxes_{strip_uid}"):
            try:
                predicted_boxes = predict_crop_boxes(
                    image_path,
                    selected_crop_model.get("model_path", ""),
                    rectangle_size_px=(int(fixed_crop_w), int(fixed_crop_h)),
                    expected_count=expected_count,
                )
            except Exception as exc:
                st.error(f"Crop prediction failed: {exc}")
            else:
                predicted = boxes_to_dataframe(predicted_boxes)
                for column in [
                    "strip_uid",
                    "date",
                    "group_id",
                    "set_id",
                    "strip_id",
                    "raw_image_path",
                    "corrected_image_path",
                    "reaction_time_min",
                    "reference_used",
                    "reference_roi",
                ]:
                    predicted[column] = first.get(column, "")
                predicted["crop_image_path"] = ""
                upsert_crop_metadata(predicted[CROP_METADATA_COLUMNS])
                from ui.analysis_state import invalidate_strip_analysis
                invalidate_strip_analysis(strip_uid, invalidate_masks=True)
                draw_tube_overlay(image_path, predicted.to_dict("records"), overlay_image_path(date_value, group_id, set_id, strip_id, strip_uid))
                st.success("Predicted fixed-size rectangular crop boxes. Review them below, then save crops.")
                st.rerun()

    if not has_valid_crop_boxes(crop_rows, expected_count=expected_count):
        st.info("Estimate tube boundaries, review the rectangles, then save the tube crops.")
        return

    editable = crop_rows[["tube_position", "x", "y", "w", "h", "exclude", "bottom_trim_fraction", "source"]].copy()
    for column in ["tube_position", "x", "y", "w", "h"]:
        editable[column] = pd.to_numeric(editable[column], errors="coerce").fillna(0).astype(int)
    editable["bottom_trim_fraction"] = pd.to_numeric(editable["bottom_trim_fraction"], errors="coerce").fillna(0.04)
    st.caption("Review the crop boxes. Manual edits are allowed, but every saved crop will be resized to the same analysis size.")
    edited = st.data_editor(
        editable,
        hide_index=True,
        num_rows="fixed",
        column_config={
            "tube_position": st.column_config.NumberColumn("Tube position", disabled=True),
            "exclude": st.column_config.CheckboxColumn("Exclude"),
            "bottom_trim_fraction": st.column_config.NumberColumn("Bottom label trim", min_value=0.0, max_value=0.35, step=0.01),
            "source": st.column_config.TextColumn("Source", disabled=True),
        },
        key=f"tube_crop_editor_{strip_uid}",
    )

    edited_clean = edited.copy()
    for column in ["tube_position", "x", "y", "w", "h"]:
        edited_clean[column] = pd.to_numeric(edited_clean[column], errors="coerce")
    edited_clean = edited_clean.dropna(subset=["tube_position", "x", "y", "w", "h"])
    edited_clean = edited_clean[(edited_clean["w"] > 0) & (edited_clean["h"] > 0)].copy()
    for column in ["tube_position", "x", "y", "w", "h"]:
        edited_clean[column] = edited_clean[column].astype(int)
    if edited_clean.empty:
        st.warning("No valid crop boxes are available to preview or save.")
        return
    if len(edited_clean) != expected_count:
        st.warning(f"Expected {expected_count} tube boxes, but {len(edited_clean)} valid box(es) are currently defined.")

    overlay_path = draw_tube_overlay(image_path, edited_clean.to_dict("records"), overlay_image_path(date_value, group_id, set_id, strip_id, strip_uid))
    st.image(overlay_path, caption="Current tube crop boxes", width="stretch")

    margin_px = st.number_input("Crop margin (pixels)", min_value=0, max_value=80, value=8, step=1, key=f"crop_margin_{strip_uid}")
    if st.button("Save fixed-size tube crops", type="primary", key=f"save_crops_{strip_uid}", disabled=len(edited_clean) != expected_count):
        updated = edited_clean.copy()
        for column in [
            "strip_uid",
            "date",
            "group_id",
            "set_id",
            "strip_id",
            "raw_image_path",
            "corrected_image_path",
            "reaction_time_min",
            "reference_used",
            "reference_roi",
        ]:
            updated[column] = first.get(column, "")
        cropped = crop_all_tubes(
            image_path,
            updated,
            CROPS_DIR,
            date_token(date_value),
            set_id,
            strip_id,
            group_id=group_id,
            strip_uid=strip_uid,
            margin_px=int(margin_px),
            target_size=(256, 512),
        )
        upsert_crop_metadata(cropped[CROP_METADATA_COLUMNS])
        save_initial_manifest_from_crops(cropped[CROP_METADATA_COLUMNS])
        from ui.analysis_state import invalidate_strip_analysis
        invalidate_strip_analysis(strip_uid, invalidate_masks=True)
        draw_tube_overlay(image_path, cropped.to_dict("records"), overlay_image_path(date_value, group_id, set_id, strip_id, strip_uid))
        st.success(f"Saved {len(cropped)} fixed-size tube crop(s).")
        crop_rows = crop_rows_for_strip(date_value, set_id, strip_id, strip_uid=strip_uid)

    crop_paths = [path for path in crop_rows.get("crop_image_path", []) if is_existing_path(path)]
    if crop_paths:
        st.subheader("Saved tube crops")
        columns = st.columns(4)
        for idx, path in enumerate(crop_paths):
            with columns[idx % 4]:
                st.image(path, caption=Path(path).stem, width="stretch")
