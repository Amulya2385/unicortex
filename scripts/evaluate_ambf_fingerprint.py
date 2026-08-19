from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import silhouette_score

from src.ambf.representation import (
    MODALITY_FEATURES,
    ModalityRepresentationConfig,
    fit_ambf_representation,
    representation_summary,
)
from src.ambf.split import (
    create_stratified_measurement_split,
)


DATASET_PATH = Path(
    "data/processed/behavioural_features/"
    "k001_behavioural_features.parquet"
)

OUTPUT_DIR = Path(
    "data/processed/ambf_evaluation"
)

REPRESENTATION_VERSION = (
    "ambf-representation-v1"
)


CONFIGS = [
    ModalityRepresentationConfig(
        "mechanical",
        4,
    ),
    ModalityRepresentationConfig(
        "electrical",
        3,
    ),
    ModalityRepresentationConfig(
        "vibration",
        5,
    ),
]


def validate_provenance(
    frame: pd.DataFrame,
) -> None:
    """
    Validate the provenance fields required for
    research-grade measurement-level evaluation.
    """

    required_columns = [
        "machine_id",
        "measurement_id",
        "source_file",
        "operating_condition",
        "window_id",
        "window_index",
    ]

    missing = [
        column
        for column in required_columns
        if column not in frame.columns
    ]

    if missing:
        raise AssertionError(
            "Missing provenance columns: "
            f"{missing}"
        )

    if frame[
        "window_id"
    ].duplicated().any():
        raise AssertionError(
            "Duplicate window IDs detected."
        )

    if frame[
        required_columns
    ].isna().any().any():
        raise AssertionError(
            "Missing provenance values detected."
        )


def calculate_condition_structure(
    frame: pd.DataFrame,
    vectors: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Quantify within-condition compactness and
    between-condition separation in AMBF space.
    """

    conditions = (
        frame[
            "operating_condition"
        ]
        .astype(str)
        .to_numpy()
    )

    unique_conditions = sorted(
        np.unique(conditions)
    )

    within_records = []

    for condition in unique_conditions:
        indices = np.where(
            conditions == condition
        )[0]

        condition_vectors = vectors[
            indices
        ]

        if len(condition_vectors) < 2:
            continue

        distances = cdist(
            condition_vectors,
            condition_vectors,
            metric="euclidean",
        )

        upper = distances[
            np.triu_indices_from(
                distances,
                k=1,
            )
        ]

        within_records.append(
            {
                "operating_condition": condition,
                "n_windows": len(
                    condition_vectors
                ),
                "within_condition_mean_distance": (
                    float(np.mean(upper))
                ),
                "within_condition_median_distance": (
                    float(np.median(upper))
                ),
                "within_condition_p95_distance": (
                    float(
                        np.percentile(
                            upper,
                            95,
                        )
                    )
                ),
            }
        )

    within = pd.DataFrame(
        within_records
    )

    between_records = []

    for condition_a, condition_b in combinations(
        unique_conditions,
        2,
    ):
        indices_a = np.where(
            conditions == condition_a
        )[0]

        indices_b = np.where(
            conditions == condition_b
        )[0]

        distances = cdist(
            vectors[indices_a],
            vectors[indices_b],
            metric="euclidean",
        )

        between_records.append(
            {
                "condition_a": condition_a,
                "condition_b": condition_b,
                "n_pairs": int(
                    distances.size
                ),
                "between_condition_mean_distance": (
                    float(np.mean(distances))
                ),
                "between_condition_median_distance": (
                    float(np.median(distances))
                ),
                "between_condition_p05_distance": (
                    float(
                        np.percentile(
                            distances,
                            5,
                        )
                    )
                ),
                "between_condition_p95_distance": (
                    float(
                        np.percentile(
                            distances,
                            95,
                        )
                    )
                ),
            }
        )

    between = pd.DataFrame(
        between_records
    )

    return within, between


def calculate_modality_structure(
    representation,
    validation: pd.DataFrame,
) -> pd.DataFrame:
    """
    Characterize the magnitude distribution of each
    modality-specific AMBF subspace.
    """

    transformed = representation.transform(
        validation
    )

    records = []

    for modality in MODALITY_FEATURES:
        vectors = transformed[
            modality
        ]

        if not np.all(
            np.isfinite(vectors)
        ):
            raise AssertionError(
                f"Non-finite AMBF values "
                f"found for {modality}."
            )

        norms = np.linalg.norm(
            vectors,
            axis=1,
        )

        records.append(
            {
                "modality": modality,
                "dimensions": vectors.shape[1],
                "mean_l2_magnitude": float(
                    np.mean(norms)
                ),
                "median_l2_magnitude": float(
                    np.median(norms)
                ),
                "p95_l2_magnitude": float(
                    np.percentile(
                        norms,
                        95,
                    )
                ),
                "mean_squared_magnitude": float(
                    np.mean(norms ** 2)
                ),
            }
        )

    return pd.DataFrame(
        records
    )


def calculate_compression(
    representation,
) -> pd.DataFrame:
    """
    Quantify dimensionality reduction and retained
    variance for each AMBF modality.
    """

    rows = []

    for modality in MODALITY_FEATURES:
        model = representation.modalities[
            modality
        ]

        original = (
            model.n_input_features
        )

        reduced = (
            model.n_components
        )

        rows.append(
            {
                "modality": modality,
                "original_features": original,
                "ambf_components": reduced,
                "feature_reduction_ratio": (
                    1.0
                    - reduced / original
                ),
                "retained_variance": (
                    model.cumulative_explained_variance
                ),
            }
        )

    original_total = sum(
        len(features)
        for features in MODALITY_FEATURES.values()
    )

    ambf_total = (
        representation.dimensions
    )

    rows.append(
        {
            "modality": "fused",
            "original_features": original_total,
            "ambf_components": ambf_total,
            "feature_reduction_ratio": (
                1.0
                - ambf_total / original_total
            ),
            "retained_variance": np.nan,
        }
    )

    return pd.DataFrame(rows)


def deterministic_transformation_check(
    representation,
    validation: pd.DataFrame,
) -> dict[str, float]:
    """
    Confirm that repeated transformation of identical
    input data produces identical AMBF vectors.
    """

    first = (
        representation.transform_fused(
            validation
        )
    )

    second = (
        representation.transform_fused(
            validation
        )
    )

    difference = np.abs(
        first - second
    )

    return {
        "max_absolute_difference": float(
            np.max(difference)
        ),
        "mean_absolute_difference": float(
            np.mean(difference)
        ),
    }


def silhouette_analysis(
    frame: pd.DataFrame,
    vectors: np.ndarray,
) -> pd.DataFrame:
    """
    Descriptive operating-condition separation metric.

    This is NOT an anomaly or fault-detection metric.
    """

    labels = (
        frame[
            "operating_condition"
        ]
        .astype(str)
        .to_numpy()
    )

    unique_labels = np.unique(
        labels
    )

    if len(unique_labels) < 2:
        raise AssertionError(
            "Silhouette analysis requires at least "
            "two operating conditions."
        )

    score = silhouette_score(
        vectors,
        labels,
        metric="euclidean",
    )

    return pd.DataFrame(
        [
            {
                "metric": (
                    "operating_condition_silhouette"
                ),
                "value": float(score),
                "status": "descriptive",
                "interpretation_scope": (
                    "operating_condition_structure"
                ),
            }
        ]
    )


def build_condition_coverage(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """
    Record the actual validation population by condition.
    """

    coverage = (
        frame.groupby(
            "operating_condition",
            sort=True,
        )
        .agg(
            validation_windows=(
                "window_id",
                "count",
            ),
            validation_measurements=(
                "measurement_id",
                "nunique",
            ),
        )
        .reset_index()
    )

    return coverage


def main() -> None:
    print("=" * 80)
    print(
        "UNICORTEX AMBF REPRESENTATION EVALUATION"
    )
    print("=" * 80)

    dataframe = pd.read_parquet(
        DATASET_PATH
    )

    print()
    print("Input dataset:")
    print(
        f"  Rows: {len(dataframe)}"
    )
    print(
        f"  Columns: {len(dataframe.columns)}"
    )

    validate_provenance(
        dataframe
    )

    # ---------------------------------------------------------
    # Canonical stratified measurement-level split
    # ---------------------------------------------------------

    split = (
        create_stratified_measurement_split(
            dataframe,
            validation_measurements_per_condition=5,
        )
    )

    training = split.training
    validation = split.validation

    overlap = (
        split.overlapping_measurements()
    )

    if overlap:
        raise AssertionError(
            "Measurement-level leakage detected: "
            f"{sorted(overlap)}"
        )

    training_measurements = (
        len(
            split.training_measurements
        )
    )

    validation_measurements = (
        len(
            split.validation_measurements
        )
    )

    print()
    print(
        "Canonical stratified measurement-level split:"
    )
    print(
        f"  Training measurements: "
        f"{training_measurements}"
    )
    print(
        f"  Validation measurements: "
        f"{validation_measurements}"
    )
    print(
        f"  Training windows: "
        f"{len(training)}"
    )
    print(
        f"  Validation windows: "
        f"{len(validation)}"
    )
    print(
        f"  Overlapping measurements: "
        f"{len(overlap)}"
    )

    print()
    print(
        "Training measurements by condition:"
    )
    print(
        split.training_measurements[
            "operating_condition"
        ]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print()
    print(
        "Validation measurements by condition:"
    )
    print(
        split.validation_measurements[
            "operating_condition"
        ]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # ---------------------------------------------------------
    # Validation condition coverage
    # ---------------------------------------------------------

    coverage = build_condition_coverage(
        validation
    )

    print()
    print(
        "Validation operating-condition coverage:"
    )
    print(
        coverage.to_string(
            index=False
        )
    )

    expected_conditions = {
        "N09_M07_F10",
        "N15_M01_F10",
        "N15_M07_F04",
        "N15_M07_F10",
    }

    observed_conditions = set(
        validation[
            "operating_condition"
        ].astype(str)
    )

    if observed_conditions != (
        expected_conditions
    ):
        raise AssertionError(
            "Validation condition coverage mismatch. "
            f"Expected {sorted(expected_conditions)}, "
            f"found {sorted(observed_conditions)}."
        )

    # ---------------------------------------------------------
    # Fit AMBF only on training measurements
    # ---------------------------------------------------------

    representation = (
        fit_ambf_representation(
            training,
            CONFIGS,
        )
    )

    validation_vectors = (
        representation.transform_fused(
            validation
        )
    )

    if validation_vectors.shape != (
        len(validation),
        representation.dimensions,
    ):
        raise AssertionError(
            "Unexpected AMBF validation shape."
        )

    if not np.all(
        np.isfinite(
            validation_vectors
        )
    ):
        raise AssertionError(
            "Non-finite values detected "
            "in validation AMBF vectors."
        )

    print()
    print("AMBF representation:")
    print(
        f"  Dimensions: "
        f"{representation.dimensions}"
    )

    # ---------------------------------------------------------
    # Representation summary
    # ---------------------------------------------------------

    summary = representation_summary(
        representation
    )

    print()
    print("Representation summary:")
    print(
        summary[
            [
                "modality",
                "original_features",
                "components",
                "explained_variance",
            ]
        ].to_string(index=False)
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary.to_csv(
        OUTPUT_DIR
        / "representation_summary.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # Compression
    # ---------------------------------------------------------

    compression = (
        calculate_compression(
            representation
        )
    )

    compression.to_csv(
        OUTPUT_DIR
        / "compression_analysis.csv",
        index=False,
    )

    print()
    print("Compression analysis:")
    print(
        compression.to_string(
            index=False
        )
    )

    # ---------------------------------------------------------
    # Condition coverage output
    # ---------------------------------------------------------

    coverage.to_csv(
        OUTPUT_DIR
        / "condition_coverage.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # Within / between condition structure
    # ---------------------------------------------------------

    within, between = (
        calculate_condition_structure(
            validation,
            validation_vectors,
        )
    )

    if len(within) != (
        len(expected_conditions)
    ):
        raise AssertionError(
            "Within-condition analysis did not "
            "produce one record per condition."
        )

    if len(between) != (
        len(expected_conditions)
        * (len(expected_conditions) - 1)
        // 2
    ):
        raise AssertionError(
            "Between-condition analysis did not "
            "produce all condition pairs."
        )

    within.to_csv(
        OUTPUT_DIR
        / "within_condition_structure.csv",
        index=False,
    )

    between.to_csv(
        OUTPUT_DIR
        / "between_condition_structure.csv",
        index=False,
    )

    print()
    print(
        "Within-condition AMBF structure:"
    )
    print(
        within.to_string(
            index=False
        )
    )

    print()
    print(
        "Between-condition AMBF structure:"
    )
    print(
        between.to_string(
            index=False
        )
    )

    # ---------------------------------------------------------
    # Modality structure
    # ---------------------------------------------------------

    modality = (
        calculate_modality_structure(
            representation,
            validation,
        )
    )

    modality.to_csv(
        OUTPUT_DIR
        / "modality_structure.csv",
        index=False,
    )

    print()
    print("Modality structure:")
    print(
        modality.to_string(
            index=False
        )
    )

    # ---------------------------------------------------------
    # Operating-condition separation
    # ---------------------------------------------------------

    silhouette = silhouette_analysis(
        validation,
        validation_vectors,
    )

    silhouette.to_csv(
        OUTPUT_DIR
        / "operating_condition_separation.csv",
        index=False,
    )

    print()
    print(
        "Operating-condition separation:"
    )
    print(
        silhouette.to_string(
            index=False
        )
    )

    # ---------------------------------------------------------
    # Determinism
    # ---------------------------------------------------------

    deterministic = (
        deterministic_transformation_check(
            representation,
            validation,
        )
    )

    deterministic_frame = pd.DataFrame(
        [deterministic]
    )

    deterministic_frame.to_csv(
        OUTPUT_DIR
        / "determinism_check.csv",
        index=False,
    )

    print()
    print("Determinism:")
    print(
        f"  Maximum absolute difference: "
        f"{deterministic['max_absolute_difference']:.12f}"
    )
    print(
        f"  Mean absolute difference: "
        f"{deterministic['mean_absolute_difference']:.12f}"
    )

    if (
        deterministic[
            "max_absolute_difference"
        ]
        != 0.0
    ):
        raise AssertionError(
            "AMBF transformation is not deterministic."
        )

    # ---------------------------------------------------------
    # Measurement-level leakage audit
    # ---------------------------------------------------------

    training_measurements_set = set(
        zip(
            training["source_file"],
            training["measurement_id"],
        )
    )

    validation_measurements_set = set(
        zip(
            validation["source_file"],
            validation["measurement_id"],
        )
    )

    overlap = (
        training_measurements_set
        & validation_measurements_set
    )

    leakage = pd.DataFrame(
        [
            {
                "training_measurements": len(
                    training_measurements_set
                ),
                "validation_measurements": len(
                    validation_measurements_set
                ),
                "overlapping_measurements": len(
                    overlap
                ),
            }
        ]
    )

    leakage.to_csv(
        OUTPUT_DIR
        / "measurement_leakage_audit.csv",
        index=False,
    )

    print()
    print(
        "Measurement leakage audit:"
    )
    print(
        f"  Overlapping measurements: "
        f"{len(overlap)}"
    )

    if overlap:
        raise AssertionError(
            "Measurement-level leakage detected."
        )

    # ---------------------------------------------------------
    # Evaluation scope
    # ---------------------------------------------------------

    scope = pd.DataFrame(
        [
            {
                "evaluation_scope": (
                    "healthy_reference_representation"
                ),
                "machine": "K001",
                "health_state": "healthy",
                "fault_detection_evaluated": False,
                "anomaly_classification_evaluated": False,
                "operating_condition_structure_evaluated": True,
                "representation_stability_evaluated": True,
                "measurement_level_leakage_checked": True,
                "canonical_stratified_split": True,
                "representation_version": (
                    REPRESENTATION_VERSION
                ),
            }
        ]
    )

    scope.to_csv(
        OUTPUT_DIR
        / "evaluation_scope.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # Final research interpretation
    # ---------------------------------------------------------

    print()
    print("=" * 80)
    print(
        "AMBF REPRESENTATION EVALUATION COMPLETE"
    )
    print("=" * 80)

    print()
    print(
        "Research interpretation:"
    )
    print(
        "  AMBF was fitted only on the training "
        "measurement population."
    )
    print(
        "  Evaluation uses all four operating "
        "conditions in held-out measurements."
    )
    print(
        "  Measurement-level leakage was explicitly checked."
    )
    print(
        "  This evaluation characterizes the AMBF "
        "representation on healthy K001 data."
    )
    print(
        "  It does not establish fault-detection "
        "performance."
    )
    print(
        "  Fault/anomaly evaluation remains "
        "a Sprint 3 responsibility."
    )

    print()
    print("Outputs:")

    for path in sorted(
        OUTPUT_DIR.glob("*.csv")
    ):
        print(
            f"  {path.resolve()}"
        )


if __name__ == "__main__":
    main()