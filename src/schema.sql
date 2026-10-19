-- SQLite schema for strip metadata, image features, masks, and model records.
CREATE TABLE IF NOT EXISTS strips (
    strip_uid TEXT PRIMARY KEY,
    strip_id TEXT,
    date TEXT,
    group_id TEXT,
    set_id TEXT,
    reaction_time_min REAL,
    raw_image_path TEXT,
    corrected_image_path TEXT,
    correction_mode TEXT,
    created_at TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS tubes (
    sample_id TEXT PRIMARY KEY,
    strip_uid TEXT,
    strip_id TEXT,
    date TEXT,
    group_id TEXT,
    set_id TEXT,
    tube_position INTEGER,
    crop_image_path TEXT,
    roi_overlay_path TEXT,
    role TEXT,
    sample_name TEXT,
    concentration_M REAL,
    concentration_label TEXT,
    target_label INTEGER,
    qc_status TEXT,
    notes TEXT,
    created_at TEXT,
    crop_box_json TEXT,
    FOREIGN KEY(strip_uid) REFERENCES strips(strip_uid)
);

CREATE TABLE IF NOT EXISTS color_corrections (
    correction_id TEXT PRIMARY KEY,
    strip_uid TEXT,
    strip_id TEXT,
    mode TEXT,
    reference_roi_json TEXT,
    measured_rgb_before_json TEXT,
    measured_rgb_after_json TEXT,
    target_rgb_json TEXT,
    channel_gains_json TEXT,
    created_at TEXT,
    FOREIGN KEY(strip_uid) REFERENCES strips(strip_uid)
);

CREATE TABLE IF NOT EXISTS roi_templates (
    roi_template_id TEXT PRIMARY KEY,
    strip_uid TEXT,
    strip_id TEXT,
    liquid_roi_json TEXT,
    pellet_roi_json TEXT,
    background_roi_json TEXT,
    tube_body_mask_json TEXT,
    mask_type TEXT,
    coordinate_type TEXT,
    created_at TEXT,
    FOREIGN KEY(strip_uid) REFERENCES strips(strip_uid)
);

CREATE TABLE IF NOT EXISTS tube_roi_overrides (
    override_id TEXT PRIMARY KEY,
    sample_id TEXT,
    liquid_roi_json TEXT,
    pellet_roi_json TEXT,
    background_roi_json TEXT,
    tube_body_mask_json TEXT,
    mask_type TEXT,
    created_at TEXT,
    FOREIGN KEY(sample_id) REFERENCES tubes(sample_id)
);

CREATE TABLE IF NOT EXISTS image_features (
    sample_id TEXT PRIMARY KEY,
    feature_json TEXT,
    created_at TEXT,
    FOREIGN KEY(sample_id) REFERENCES tubes(sample_id)
);

CREATE TABLE IF NOT EXISTS image_scores (
    sample_id TEXT PRIMARY KEY,
    raw_score REAL,
    secondary_raw_score REAL,
    ntc_normalized_score REAL,
    normalized_score REAL,
    normalized_score_clipped REAL,
    score_metric_used TEXT,
    created_at TEXT,
    FOREIGN KEY(sample_id) REFERENCES tubes(sample_id)
);

CREATE TABLE IF NOT EXISTS training_runs (
    training_id TEXT PRIMARY KEY,
    model_type TEXT,
    feature_set_name TEXT,
    feature_columns_json TEXT,
    target_column TEXT,
    validation_method TEXT,
    group_column TEXT,
    selected_strip_uids_json TEXT,
    metrics_json TEXT,
    created_at TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS model_registry (
    model_id TEXT PRIMARY KEY,
    training_id TEXT,
    model_type TEXT,
    model_path TEXT,
    selected_features_path TEXT,
    training_report_path TEXT,
    is_active INTEGER,
    created_at TEXT,
    FOREIGN KEY(training_id) REFERENCES training_runs(training_id)
);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id TEXT PRIMARY KEY,
    model_id TEXT,
    sample_id TEXT,
    strip_uid TEXT,
    strip_id TEXT,
    normalized_score REAL,
    positive_probability REAL,
    final_call TEXT,
    qc_status TEXT,
    created_at TEXT,
    FOREIGN KEY(model_id) REFERENCES model_registry(model_id),
    FOREIGN KEY(sample_id) REFERENCES tubes(sample_id)
);

CREATE TABLE IF NOT EXISTS mask_records (
    mask_id TEXT PRIMARY KEY,
    sample_id TEXT,
    strip_uid TEXT,
    mask_type TEXT,
    mask_path TEXT,
    mask_status TEXT,
    annotation_status TEXT,
    created_by TEXT,
    model_version TEXT,
    created_at TEXT,
    updated_at TEXT,
    FOREIGN KEY(sample_id) REFERENCES tubes(sample_id)
);

CREATE TABLE IF NOT EXISTS mask_features (
    sample_id TEXT PRIMARY KEY,
    feature_json TEXT,
    feature_status TEXT,
    created_at TEXT,
    FOREIGN KEY(sample_id) REFERENCES tubes(sample_id)
);

CREATE TABLE IF NOT EXISTS mask_scores (
    sample_id TEXT PRIMARY KEY,
    mask_based_release_score REAL,
    upper_lower_density_ratio REAL,
    hydrogel_area_fraction REAL,
    valid_liquid_area_fraction REAL,
    qc_flags_json TEXT,
    score_status TEXT,
    created_at TEXT,
    FOREIGN KEY(sample_id) REFERENCES tubes(sample_id)
);
