"""Baseline joint multilabel prediction from FEAT+FIX brain connectivity.

Fill in the file paths and column names below before running:
    mllabiome examples/brain_baseline_sweep.py --stage all

The FEAT+FIX manifest must contain sample_id, clean_bold_path, and
 design_fsf_path. BOLD and atlas must already share the same space and grid.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from mllabiome import mll


# ---------------------------------------------------------------------------
# Paths and identifiers: replace these placeholders with your project values.
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
EXPERIMENT_DIR = HERE / "runs" / "brain_baseline_multilabel"
FEATFIX_MANIFEST = Path("/path/to/featfix_manifest.tsv")
DIAGNOSIS_METADATA = Path("/path/to/participant_diagnoses.csv")
ATLAS_PATH = Path("/path/to/atlas_in_the_same_space_as_clean_bold.nii.gz")

SAMPLE_ID_COL = "participant_id"  # same participant IDs as in the manifest
DIAGNOSIS_TARGETS = (
    "diagnosis_1",  # replace with five binary 0/1 columns
    "diagnosis_2",
    "diagnosis_3",
    "diagnosis_4",
    "diagnosis_5",
)
# Optional. Set to a column present in DIAGNOSIS_METADATA for repeated sessions
# or related samples; otherwise leave None. Never use diagnosis as a group.
SUBJECT_ID_COL: str | None = None
GROUP_COL: str | None = None  # optional site/family/group column for splitting

# Parcellation: atlas labels must be integer ROI labels 1..N (background 0).
N_PARCELS = 100
# These are explicit attestations required by FEAT+FIX input. Keep True only
# after verifying ROI order and exact spatial alignment against every BOLD run.
ATLAS_ORDER_VERIFIED = True
ATLAS_SPACE_VERIFIED = True

# Map raw FEAT/BIDS IDs (e.g. "sub-001") to SAMPLE_ID_COL values when needed.
# Use None if the identifiers already match exactly.
BRAIN_SAMPLE_ID_MAP: dict[str, str] | None = None

# Choose correlation and partial correlation as the initial feature families.
# FC uses one value per unique parcel pair (upper triangle; diagonal omitted).
BRAIN_REPRESENTATIONS = (
    mll.BrainRepresentation("pearson_fc", parcels=N_PARCELS),
    mll.BrainRepresentation("partial_fc", parcels=N_PARCELS),
)

BRAIN = mll.Brain(
    derivatives_dir=None,
    input_type="feat_fix",
    featfix_manifest=FEATFIX_MANIFEST,
    representations=BRAIN_REPRESENTATIONS,
    atlas_paths={N_PARCELS: ATLAS_PATH},
    atlas_order_verified=ATLAS_ORDER_VERIFIED,
    atlas_space_verified=ATLAS_SPACE_VERIFIED,
    sample_id_map=BRAIN_SAMPLE_ID_MAP,
    layout="modalities",
    n_jobs="auto",
)


def _build_joint_feature_table() -> tuple[Path, tuple[str, ...]]:
    """Prepare parcel FC and join features to labels by participant ID."""
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    prepared = BRAIN.prepare(EXPERIMENT_DIR / "brain_representations")

    metadata = pd.read_csv(DIAGNOSIS_METADATA, sep=None, engine="python", dtype=str)
    required_metadata = {SAMPLE_ID_COL, *DIAGNOSIS_TARGETS}
    if SUBJECT_ID_COL:
        required_metadata.add(SUBJECT_ID_COL)
    if GROUP_COL:
        required_metadata.add(GROUP_COL)
    missing = sorted(required_metadata - set(metadata.columns))
    if missing:
        raise ValueError(f"Diagnosis metadata is missing required columns: {missing!r}.")
    metadata[SAMPLE_ID_COL] = metadata[SAMPLE_ID_COL].astype(str).str.strip()
    if metadata[SAMPLE_ID_COL].eq("").any() or metadata[SAMPLE_ID_COL].duplicated().any():
        raise ValueError("Diagnosis metadata IDs must be nonempty and unique.")
    for target in DIAGNOSIS_TARGETS:
        values = metadata[target].astype("string").str.strip().str.casefold()
        if values.isna().any() or not values.isin({"0", "1"}).all():
            raise ValueError(
                f"{target!r} must contain complete binary 0/1 labels. "
                "Do not encode unknown diagnoses as 0; resolve or exclude them first."
            )
        metadata[target] = values.astype("int8")

    # Each representation is stored as a Parquet table with one row per subject.
    feature_tables = []
    for modality in prepared.modalities:
        paths = modality.path if isinstance(modality.path, tuple) else (modality.path,)
        for path in paths:
            frame = pd.read_parquet(path)
            if "sample_id" not in frame.columns:
                raise ValueError(f"Brain representation lacks sample_id: {path}")
            frame["sample_id"] = frame["sample_id"].astype(str).str.strip()
            if modality.sample_id_map is not None:
                missing_ids = set(frame["sample_id"]) - set(modality.sample_id_map)
                if missing_ids:
                    raise ValueError(f"Unmapped brain IDs: {sorted(missing_ids)[:5]!r}.")
                frame["sample_id"] = frame["sample_id"].map(modality.sample_id_map)
            if frame["sample_id"].duplicated().any():
                raise ValueError(f"Duplicate IDs in brain representation: {path}")
            feature_tables.append(frame)
    if not feature_tables:
        raise ValueError("Brain preparation produced no feature tables.")

    features = feature_tables[0]
    for frame in feature_tables[1:]:
        duplicate_features = set(features.columns) & set(frame.columns) - {"sample_id"}
        if duplicate_features:
            raise ValueError(
                f"Brain representations have duplicate feature names: "
                f"{sorted(duplicate_features)[:5]!r}."
            )
        features = features.merge(
            frame, on="sample_id", how="inner", validate="one_to_one", sort=False
        )
    metadata_ids = set(metadata[SAMPLE_ID_COL])
    feature_ids = set(features["sample_id"])
    if metadata_ids != feature_ids:
        raise ValueError(
            "Diagnosis and brain participant IDs must match exactly. "
            f"Missing brain data: {sorted(metadata_ids - feature_ids)[:5]!r}; "
            f"missing diagnoses: {sorted(feature_ids - metadata_ids)[:5]!r}."
        )
    # Preserve the metadata order; all features are explicitly selected below.
    features = features.rename(columns={"sample_id": SAMPLE_ID_COL})
    combined = metadata.merge(
        features, on=SAMPLE_ID_COL, how="inner", validate="one_to_one", sort=False
    )
    feature_cols = tuple(column for column in features.columns if column != SAMPLE_ID_COL)
    numeric = combined.loc[:, feature_cols].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Connectivity features contain missing or non-finite values.")
    combined.loc[:, feature_cols] = numeric

    data_path = EXPERIMENT_DIR / "brain_connectivity_multilabel_dataset.csv"
    combined.to_csv(data_path, index=False)
    return data_path, feature_cols


# ---------------------------------------------------------------------------
# Joint multi-label prediction and compatible Mllabiome stages.
# ---------------------------------------------------------------------------
EVALUATION = mll.Evaluation(
    protocol="repeated_nested_cv",
    outer_folds=5,
    inner_folds=3,
    repeats=2,
    optimize_metric="log_loss",
    random_state=42,
    n_jobs=1,
)

MODELS = (
    (
        "JointRF_300",
        RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        ),
    ),
    (
        "JointExtraTrees_300",
        ExtraTreesClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        ),
    ),
    (
        "JointMLP_64_32",
        mll.JointMLPClassifier(
            hidden_layer_sizes=(64, 32),
            dropout=0.1,
            epochs=80,
            batch_size=32,
            random_state=42,
        ),
    ),
)

ENSEMBLE = mll.Ensemble(
    max_sizes=(2,),
    selection_strategies=(
        "top_k",
        "best_per_learner_type",
        "performance_diversity",
        "caruana",
        "super_learner",
    ),
    aggregation_strategies=("mean_proba", "weighted_mean_proba", "median_proba"),
    optimize_metric="log_loss",
)

EXPLAINABILITY = mll.Explainability(
    targets=("mpma_b",),
    profile="screening",
    methods=(mll.Permutation(n_repeats=5, scoring="log_loss"),),
    top_k=30,
    random_state=42,
)


def build_sweep() -> mll.Sweep:
    feature_path, feature_cols = _build_joint_feature_table()
    data = mll.Data(
        abundance_path=feature_path,
        format="wide_csv",
        sample_id_col=SAMPLE_ID_COL,
        target_col=DIAGNOSIS_TARGETS,
        task="multilabel",
        feature_cols=feature_cols,
        metadata_cols=tuple(DIAGNOSIS_TARGETS),
        group_col=GROUP_COL,
        subject_id_col=SUBJECT_ID_COL,
    )
    return mll.Sweep(
        data=data,
        experiment_dir=EXPERIMENT_DIR,
        title="Brain connectivity · joint five-diagnosis baseline",
        resolutions=(("raw", ("all",)),),
        # Signed Pearson/Fisher-z and partial-connectivity values are not
        # compositional counts; identity keeps their scale and sign intact.
        count_transformations=(mll.Transformation("identity"),),
        learners=MODELS,
        evaluation=EVALUATION,
        gate=mll.QualificationGate(enabled=False),
        ensemble=ENSEMBLE,
        explainability=EXPLAINABILITY,
        explore_enabled=False,
    )