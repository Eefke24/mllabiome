"""Nested-CV regression of fixed-reference PCA domain scores from synthetic microbiome data."""

from __future__ import annotations

from pathlib import Path

from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor

from mllabiome import mll


HERE = Path(__file__).resolve().parent
TITLE = "MINDset fixed-reference PCA domain-score regression sweep"
EXPERIMENT_DIR = HERE / "runs" / "Mindset-rdoc-fixed-reference-targets-regression"

METADATA = mll.Metadata(
    metadata_path=HERE / "data" / "MINDset_simulation" / "simulated_metadata_rdoc_ptqCC_with_targets.tsv",
)

DOMAINS = (
    "Negative_Valence",
    "Cognitive_Systems",
    "Arousal_Regulatory",
    "Social_Processes",
)

DATA = mll.Data(
    abundance_path=HERE / "data" / "MINDset_simulation" / "simulated_biome_rdoc_ptqCC_signal.tsv",
    metadata=METADATA,
    format="metaphlan_tsv",
    sample_id_col="Deelnemerscode",
    subject_id_col="Deelnemerscode",
    target_col=DOMAINS,
    task="regression",
    target_tasks={domain: "regression" for domain in DOMAINS},
)

RESOLUTIONS = (
    ("family", ("family",)),
    ("genus", ("genus",)),
    ("family-genus", ("family", "genus")),
)

COUNT_TRANSFORMATIONS = (
    mll.Transformation("relative_abundance", composition_scope="joint"),
    mll.Transformation("hellinger", composition_scope="joint"),
    mll.Transformation("clr", composition_scope="joint"),
)


MODELS = (
    (
        "RF_1000_msl5",
        RandomForestRegressor(
            n_estimators=1000,
            min_samples_leaf=5,
            n_jobs=1,
            random_state=42,
        ),
    ),
    (
        "ExtraTrees_1000_msl5",
        ExtraTreesRegressor(
            n_estimators=1000,
            min_samples_leaf=5,
            max_features=1.0,
            n_jobs=1,
            random_state=42,
        ),
    ),
    (
        "XGB_250_lr0.1",
        XGBRegressor(
            learning_rate=0.1,
            n_estimators=250,
            max_depth=3,
            objective="reg:squarederror",
            eval_metric="rmse",
            n_jobs=1,
            random_state=42,
        ),
    ),
    ("Ridge_Base", Ridge(alpha=1.0)),
)

EXPLORE = mll.Explore(differential_abundance="clr")

EVALUATION = mll.Evaluation(
    optimize_metric="rmse",
    outer_folds=5,
    inner_folds=3,
    repeats=2,
    n_jobs=2,
)

GATE = mll.QualificationGate(enabled=False)

ENSEMBLE = mll.Ensemble(
    include_inactive=True,
    max_sizes=(3, 5, 10),
    selection_strategies=(
        "top_k",
        "best_per_resolution",
        "best_per_learner_type",
        "caruana",
        "super_learner",
    ),
    aggregation_strategies=(
        "mean_prediction",
        "weighted_mean_prediction",
        "median_prediction",
    ),
    optimize_metric="rmse",
)

EXPLAINABILITY = mll.Explainability(
    targets=("mpma_b",),
    profile="screening",
    methods=(
        mll.Permutation(),
        mll.ALE(),
        mll.LIME(),
    ),
    classes="auto",
)

ROBUSTNESS = mll.Robustness(
    targets=("mpma_b", "mpma_e"),
    top_k=30,
    bootstrap_replicates=2000,
)

SWEEP = mll.Sweep(
    data=DATA,
    experiment_dir=EXPERIMENT_DIR,
    title=TITLE,
    resolutions=RESOLUTIONS,
    count_transformations=COUNT_TRANSFORMATIONS,
    learners=MODELS,
    explore=EXPLORE,
    evaluation=EVALUATION,
    gate=GATE,
    ensemble=ENSEMBLE,
    explainability=EXPLAINABILITY,
    robustness=ROBUSTNESS,
)




