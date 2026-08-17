from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import json

import numpy as np
import pandas as pd

from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "behavioural_features"
    / "k001_behavioural_features.parquet"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ambf_baseline"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


# ---------------------------------------------------------------------
# Identity / contextual columns
# ---------------------------------------------------------------------

IDENTITY_COLUMNS = {
    "machine_id",
    "measurement_id",
    "file_measurement_index",
    "speed_code",
    "torque_code",
    "force_code",
    "operating_condition",
    "revision_major",
    "revision_minor",
    "source_file",
    "window_id",
    "window_index",
    "window_start_time",
    "window_end_time",
    "window_center_time",
    "temperature",
    "temperature_timestamp",
    "temperature_source_index",
    "temperature_time_offset_seconds",
}


# ---------------------------------------------------------------------
# AMBF physical modalities
# ---------------------------------------------------------------------

FEATURE_GROUPS = {
    "mechanical": [
        "force_mean",
        "force_std",
        "force_min",
        "force_max",
        "speed_mean",
        "speed_std",
        "speed_min",
        "speed_max",
        "torque_mean",
        "torque_std",
        "torque_min",
        "torque_max",
    ],

    "electrical": [
        "phase_current_1_mean",
        "phase_current_1_rms",
        "phase_current_1_std",
        "phase_current_1_peak_to_peak",
        "phase_current_2_mean",
        "phase_current_2_rms",
        "phase_current_2_std",
        "phase_current_2_peak_to_peak",
    ],

    "vibration": [
        "vibration_1_rms",
        "vibration_1_std",
        "vibration_1_peak_absolute",
        "vibration_1_peak_to_peak",
        "vibration_1_crest_factor",
        "vibration_1_kurtosis",
        "vibration_1_skewness",
        "vibration_1_dominant_frequency_hz",
        "vibration_1_spectral_centroid_hz",
        "vibration_1_spectral_bandwidth_hz",
        "vibration_1_spectral_entropy",
        "vibration_1_spectral_energy",
    ],
}


# ---------------------------------------------------------------------
# PCA configuration derived from Sprint 1.11
# ---------------------------------------------------------------------

PCA_COMPONENTS = {
    "mechanical": 4,
    "electrical": 3,
    "vibration": 5,
}


@dataclass
class ModalityModel:
    """
    Fitted AMBF representation for one physical modality.
    """

    scaler: StandardScaler
    pca: PCA


@dataclass
class ContextBaseline:
    """
    Healthy AMBF baseline for one operating condition.
    """

    covariance_model: LedoitWolf
    mean_vector: np.ndarray
    sample_count: int


# ---------------------------------------------------------------------
# Measurement-aware split
# ---------------------------------------------------------------------

def create_measurement_split(
    dataframe: pd.DataFrame,
    validation_fraction: float = 0.25,
    random_seed: int = 42,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    """
    Split healthy measurements rather than individual windows.

    This prevents overlapping windows from the same measurement
    appearing in both training and validation sets.
    """

    rng = np.random.default_rng(
        random_seed
    )

    measurement_table = (
        dataframe[
            [
                "operating_condition",
                "measurement_id",
            ]
        ]
        .drop_duplicates()
        .sort_values(
            [
                "operating_condition",
                "measurement_id",
            ]
        )
    )

    train_ids: list[tuple[str, int]] = []
    validation_ids: list[tuple[str, int]] = []

    for condition, group in measurement_table.groupby(
        "operating_condition"
    ):

        ids = group[
            "measurement_id"
        ].to_numpy(
            dtype=int
        )

        shuffled = ids.copy()

        rng.shuffle(
            shuffled
        )

        validation_count = max(
            1,
            int(
                round(
                    len(shuffled)
                    * validation_fraction
                )
            ),
        )

        validation_part = shuffled[
            :validation_count
        ]

        train_part = shuffled[
            validation_count:
        ]

        for measurement_id in train_part:

            train_ids.append(
                (
                    condition,
                    int(
                        measurement_id
                    ),
                )
            )

        for measurement_id in validation_part:

            validation_ids.append(
                (
                    condition,
                    int(
                        measurement_id
                    ),
                )
            )

    train_keys = set(
        train_ids
    )

    validation_keys = set(
        validation_ids
    )

    train_mask = dataframe.apply(
        lambda row: (
            row["operating_condition"],
            int(row["measurement_id"]),
        ) in train_keys,
        axis=1,
    )

    validation_mask = dataframe.apply(
        lambda row: (
            row["operating_condition"],
            int(row["measurement_id"]),
        ) in validation_keys,
        axis=1,
    )

    train_df = dataframe[
        train_mask
    ].copy()

    validation_df = dataframe[
        validation_mask
    ].copy()

    if set(
        zip(
            train_df[
                "operating_condition"
            ],
            train_df[
                "measurement_id"
            ],
        )
    ).intersection(
        set(
            zip(
                validation_df[
                    "operating_condition"
                ],
                validation_df[
                    "measurement_id"
                ],
            )
        )
    ):

        raise RuntimeError(
            "Measurement leakage detected between "
            "training and validation sets."
        )

    return (
        train_df,
        validation_df,
    )


# ---------------------------------------------------------------------
# Fit modality-specific AMBF representation
# ---------------------------------------------------------------------

def fit_modality_models(
    train_dataframe: pd.DataFrame,
) -> dict[str, ModalityModel]:
    """
    Fit a scaler + PCA representation independently
    for each physical modality.

    All transformations are fitted ONLY on training measurements.
    """

    models: dict[
        str,
        ModalityModel,
    ] = {}

    for modality, features in (
        FEATURE_GROUPS.items()
    ):

        scaler = StandardScaler()

        X_scaled = scaler.fit_transform(
            train_dataframe[
                features
            ].to_numpy(
                dtype=float
            )
        )

        n_components = min(
            PCA_COMPONENTS[
                modality
            ],
            X_scaled.shape[0],
            X_scaled.shape[1],
        )

        pca = PCA(
            n_components=n_components,
            random_state=42,
        )

        pca.fit(
            X_scaled
        )

        models[
            modality
        ] = ModalityModel(
            scaler=scaler,
            pca=pca,
        )

    return models


# ---------------------------------------------------------------------
# Transform dataframe into AMBF vectors
# ---------------------------------------------------------------------

def transform_to_ambf(
    dataframe: pd.DataFrame,
    models: dict[str, ModalityModel],
) -> tuple[
    np.ndarray,
    dict[str, np.ndarray],
]:
    """
    Transform raw behavioural features into a concatenated
    multimodal AMBF representation.

    Returns:
        overall AMBF matrix
        modality-specific matrices
    """

    modality_vectors: dict[
        str,
        np.ndarray,
    ] = {}

    ordered_vectors: list[
        np.ndarray
    ] = []

    for modality, features in (
        FEATURE_GROUPS.items()
    ):

        model = models[
            modality
        ]

        X = dataframe[
            features
        ].to_numpy(
            dtype=float
        )

        X_scaled = (
            model.scaler.transform(
                X
            )
        )

        X_pca = (
            model.pca.transform(
                X_scaled
            )
        )

        modality_vectors[
            modality
        ] = X_pca

        ordered_vectors.append(
            X_pca
        )

    ambf_matrix = np.concatenate(
        ordered_vectors,
        axis=1,
    )

    return (
        ambf_matrix,
        modality_vectors,
    )


# ---------------------------------------------------------------------
# Fit context-conditioned healthy baselines
# ---------------------------------------------------------------------

def fit_context_baselines(
    ambf_matrix: np.ndarray,
    dataframe: pd.DataFrame,
) -> dict[str, ContextBaseline]:
    """
    Fit a healthy AMBF distribution independently for each
    operating condition.

    Ledoit-Wolf covariance shrinkage is used because the AMBF
    dimensions can still be correlated.
    """

    baselines: dict[
        str,
        ContextBaseline,
    ] = {}

    conditions = sorted(
        dataframe[
            "operating_condition"
        ].unique()
    )

    for condition in conditions:

        mask = (
            dataframe[
                "operating_condition"
            ].to_numpy()
            == condition
        )

        condition_vectors = (
            ambf_matrix[mask]
        )

        if len(
            condition_vectors
        ) < 10:

            raise ValueError(
                f"Insufficient healthy AMBF samples "
                f"for condition '{condition}'."
            )

        covariance_model = (
            LedoitWolf()
        )

        covariance_model.fit(
            condition_vectors
        )

        mean_vector = (
            condition_vectors.mean(
                axis=0
            )
        )

        baselines[
            condition
        ] = ContextBaseline(
            covariance_model=covariance_model,
            mean_vector=mean_vector,
            sample_count=len(
                condition_vectors
            ),
        )

    return baselines


# ---------------------------------------------------------------------
# Calculate squared Mahalanobis deviation
# ---------------------------------------------------------------------

def calculate_mahalanobis_scores(
    ambf_matrix: np.ndarray,
    dataframe: pd.DataFrame,
    baselines: dict[str, ContextBaseline],
) -> pd.DataFrame:
    """
    Calculate context-conditioned AMBF behavioural deviation.

    The resulting raw score is a squared Mahalanobis distance
    from the healthy AMBF distribution for the corresponding
    operating condition.
    """

    records: list[
        dict[str, Any]
    ] = []

    for row_index, (_, row) in enumerate(
        dataframe.iterrows()
    ):

        condition = (
            row[
                "operating_condition"
            ]
        )

        baseline = baselines[
            condition
        ]

        vector = (
            ambf_matrix[
                row_index
            ]
        )

        centered = (
            vector
            - baseline.mean_vector
        )

        precision = (
            baseline.covariance_model
            .precision_
        )

        squared_distance = float(
            centered
            @ precision
            @ centered.T
        )

        records.append(
            {
                "ambf_raw_deviation": (
                    squared_distance
                ),
            }
        )

    return pd.DataFrame(
        records
    )


# ---------------------------------------------------------------------
# Modality-specific deviation
# ---------------------------------------------------------------------

def calculate_modality_deviations(
    ambf_matrix: np.ndarray,
    dataframe: pd.DataFrame,
    baselines: dict[str, ContextBaseline],
) -> pd.DataFrame:
    """
    Estimate modality-level contribution to AMBF deviation.

    This is a diagnostic decomposition, not a causal attribution.
    """

    modality_sizes = {
        modality: PCA_COMPONENTS[
            modality
        ]
        for modality in FEATURE_GROUPS
    }

    offsets: dict[
        str,
        tuple[int, int],
    ] = {}

    cursor = 0

    for modality, size in (
        modality_sizes.items()
    ):

        offsets[
            modality
        ] = (
            cursor,
            cursor + size,
        )

        cursor += size

    records: list[
        dict[str, float]
    ] = []

    for row_index, (_, row) in enumerate(
        dataframe.iterrows()
    ):

        condition = (
            row[
                "operating_condition"
            ]
        )

        baseline = baselines[
            condition
        ]

        precision = (
            baseline.covariance_model
            .precision_
        )

        centered = (
            ambf_matrix[
                row_index
            ]
            - baseline.mean_vector
        )

        modality_scores = {}

        for modality, (
            start,
            end,
        ) in offsets.items():

            modality_vector = (
                centered[
                    start:end
                ]
            )

            # Diagonal precision contribution is used
            # only as a transparent modality diagnostic.
            diagonal_precision = np.diag(
                precision[
                    start:end,
                    start:end,
                ]
            )

            score = float(
                np.sum(
                    (
                        modality_vector
                        ** 2
                    )
                    * diagonal_precision
                )
            )

            modality_scores[
                modality
            ] = max(
                score,
                0.0,
            )

        total = sum(
            modality_scores.values()
        )

        if total > 0:

            normalized = {
                f"{modality}_deviation": (
                    score / total
                )
                for modality, score
                in modality_scores.items()
            }

        else:

            normalized = {
                f"{modality}_deviation": 0.0
                for modality in modality_scores
            }

        records.append(
            normalized
        )

    return pd.DataFrame(
        records
    )


# ---------------------------------------------------------------------
# Convert raw deviation into percentile-style AMBF score
# ---------------------------------------------------------------------

def calculate_reference_percentiles(
    training_scores: np.ndarray,
    validation_scores: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
]:
    """
    Convert raw deviation scores into percentile-style scores
    using ONLY the healthy training reference distribution.

    A score near 0 means close to the healthy reference.
    A score near 1 means unusually high deviation relative
    to the healthy training population.

    This is NOT a fault probability.
    """

    sorted_reference = np.sort(
        training_scores
    )

    def percentile_score(
        values: np.ndarray,
    ) -> np.ndarray:

        positions = np.searchsorted(
            sorted_reference,
            values,
            side="right",
        )

        return (
            positions
            / len(sorted_reference)
        )

    return (
        percentile_score(
            training_scores
        ),
        percentile_score(
            validation_scores
        ),
    )


# ---------------------------------------------------------------------
# Save fitted representation metadata
# ---------------------------------------------------------------------

def save_model_summary(
    models: dict[str, ModalityModel],
    baselines: dict[str, ContextBaseline],
    train_dataframe: pd.DataFrame,
    validation_dataframe: pd.DataFrame,
) -> None:

    summary: dict[str, Any] = {
        "project": "UniCortex",
        "intelligence": "AMBF",
        "representation": {
            "type": "modality_specific_pca",
            "modalities": {},
            "total_dimensions": int(
                sum(
                    PCA_COMPONENTS.values()
                )
            ),
        },
        "baseline": {
            "type": (
                "context_conditioned_healthy_baseline"
            ),
            "distance": (
                "squared_mahalanobis"
            ),
            "covariance": (
                "LedoitWolf_shrinkage"
            ),
        },
        "split": {
            "strategy": (
                "measurement_aware"
            ),
            "training_rows": int(
                len(train_dataframe)
            ),
            "validation_rows": int(
                len(validation_dataframe)
            ),
            "training_measurements": int(
                train_dataframe[
                    "measurement_id"
                ].nunique()
            ),
            "validation_measurements": int(
                validation_dataframe[
                    "measurement_id"
                ].nunique()
            ),
        },
    }

    for modality, model in (
        models.items()
    ):

        summary[
            "representation"
            ][
                "modalities"
            ][
                modality
            ] = {
                "input_features": len(
                    FEATURE_GROUPS[
                        modality
                    ]
                ),
                "components": int(
                    model.pca.n_components_
                ),
                "explained_variance": float(
                    model.pca
                    .explained_variance_ratio_
                    .sum()
                ),
            }

    summary[
        "contexts"
    ] = {}

    for condition, baseline in (
        baselines.items()
    ):

        summary[
            "contexts"
        ][
            condition
        ] = {
            "healthy_samples": (
                baseline.sample_count
            )
        }

    output_path = (
        OUTPUT_ROOT
        / "ambf_baseline_summary.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
        )


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:

    print("=" * 80)

    print(
        "UNICORTEX AMBF HEALTHY BASELINE"
    )

    print("=" * 80)

    # -----------------------------------------------------------------
    # Load dataset
    # -----------------------------------------------------------------

    if not DATASET_PATH.exists():

        raise FileNotFoundError(
            f"Dataset not found:\n"
            f"{DATASET_PATH}"
        )

    dataframe = pd.read_parquet(
        DATASET_PATH
    )

    print(
        f"\nDataset shape: "
        f"{dataframe.shape}"
    )

    # -----------------------------------------------------------------
    # Validate healthy dataset
    # -----------------------------------------------------------------

    print(
        "\nHealth-state assumption:"
    )

    print(
        "  Current reference dataset: K001"
    )

    print(
        "  Health state: healthy"
    )

    # -----------------------------------------------------------------
    # Measurement-aware split
    # -----------------------------------------------------------------

    print(
        "\nCreating measurement-aware split..."
    )

    (
        train_dataframe,
        validation_dataframe,
    ) = create_measurement_split(
        dataframe,
        validation_fraction=0.25,
        random_seed=42,
    )

    print(
        f"  Training rows: "
        f"{len(train_dataframe)}"
    )

    print(
        f"  Validation rows: "
        f"{len(validation_dataframe)}"
    )

    print(
        f"  Training measurements: "
        f"{train_dataframe['measurement_id'].nunique()}"
    )

    print(
        f"  Validation measurements: "
        f"{validation_dataframe['measurement_id'].nunique()}"
    )

    # -----------------------------------------------------------------
    # Verify condition coverage
    # -----------------------------------------------------------------

    print(
        "\nTraining measurements by condition:"
    )

    print(
        train_dataframe.groupby(
            "operating_condition"
        )[
            "measurement_id"
        ]
        .nunique()
    )

    print(
        "\nValidation measurements by condition:"
    )

    print(
        validation_dataframe.groupby(
            "operating_condition"
        )[
            "measurement_id"
        ]
        .nunique()
    )

    # -----------------------------------------------------------------
    # Fit AMBF representation
    # -----------------------------------------------------------------

    print(
        "\nFitting modality-specific AMBF representation..."
    )

    models = fit_modality_models(
        train_dataframe
    )

    for modality, model in (
        models.items()
    ):

        explained = float(
            model.pca
            .explained_variance_ratio_
            .sum()
        )

        print(
            f"  {modality:<12}"
            f" components="
            f"{model.pca.n_components_}"
            f" | explained_variance="
            f"{explained:.6f}"
        )

    # -----------------------------------------------------------------
    # Transform training and validation data
    # -----------------------------------------------------------------

    print(
        "\nTransforming behavioural data into AMBF vectors..."
    )

    (
        train_ambf,
        train_modality_vectors,
    ) = transform_to_ambf(
        train_dataframe,
        models,
    )

    (
        validation_ambf,
        validation_modality_vectors,
    ) = transform_to_ambf(
        validation_dataframe,
        models,
    )

    print(
        f"  AMBF dimensions: "
        f"{train_ambf.shape[1]}"
    )

    # -----------------------------------------------------------------
    # Fit context-conditioned baselines
    # -----------------------------------------------------------------

    print(
        "\nFitting healthy context-conditioned baselines..."
    )

    baselines = fit_context_baselines(
        train_ambf,
        train_dataframe,
    )

    for condition, baseline in (
        baselines.items()
    ):

        print(
            f"  {condition:<15}"
            f" healthy_samples="
            f"{baseline.sample_count}"
        )

    # -----------------------------------------------------------------
    # Calculate raw AMBF deviations
    # -----------------------------------------------------------------

    print(
        "\nCalculating AMBF behavioural deviations..."
    )

    train_scores = (
        calculate_mahalanobis_scores(
            train_ambf,
            train_dataframe,
            baselines,
        )
    )

    validation_scores = (
        calculate_mahalanobis_scores(
            validation_ambf,
            validation_dataframe,
            baselines,
        )
    )

    # -----------------------------------------------------------------
    # Calculate modality diagnostics
    # -----------------------------------------------------------------

    train_modalities = (
        calculate_modality_deviations(
            train_ambf,
            train_dataframe,
            baselines,
        )
    )

    validation_modalities = (
        calculate_modality_deviations(
            validation_ambf,
            validation_dataframe,
            baselines,
        )
    )

    # -----------------------------------------------------------------
    # Reference percentile scores
    # -----------------------------------------------------------------

    (
        train_percentiles,
        validation_percentiles,
    ) = calculate_reference_percentiles(
        train_scores[
            "ambf_raw_deviation"
        ].to_numpy(),
        validation_scores[
            "ambf_raw_deviation"
        ].to_numpy(),
    )

    # -----------------------------------------------------------------
    # Build output datasets
    # -----------------------------------------------------------------

    train_output = train_dataframe[
        [
            "source_file",
            "machine_id",
            "measurement_id",
            "operating_condition",
            "window_index",
            "window_start_time",
            "window_end_time",
            "window_center_time",
        ]
    ].copy()

    train_output[
        "dataset_split"
    ] = "train"

    train_output[
        "ambf_raw_deviation"
    ] = train_scores[
        "ambf_raw_deviation"
    ].to_numpy()

    train_output[
        "ambf_reference_percentile"
    ] = train_percentiles

    train_output = pd.concat(
        [
            train_output.reset_index(
                drop=True
            ),
            train_modalities.reset_index(
                drop=True
            ),
        ],
        axis=1,
    )

    validation_output = (
        validation_dataframe[
            [
                "source_file",
                "machine_id",
                "measurement_id",
                "operating_condition",
                "window_index",
                "window_start_time",
                "window_end_time",
                "window_center_time",
            ]
        ].copy()
    )

    validation_output[
        "dataset_split"
    ] = "validation"

    validation_output[
        "ambf_raw_deviation"
    ] = validation_scores[
        "ambf_raw_deviation"
    ].to_numpy()

    validation_output[
        "ambf_reference_percentile"
    ] = validation_percentiles

    validation_output = pd.concat(
        [
            validation_output.reset_index(
                drop=True
            ),
            validation_modalities.reset_index(
                drop=True
            ),
        ],
        axis=1,
    )

    # -----------------------------------------------------------------
    # Save outputs
    # -----------------------------------------------------------------

    train_output_path = (
        OUTPUT_ROOT
        / "ambf_train_scores.csv"
    )

    validation_output_path = (
        OUTPUT_ROOT
        / "ambf_validation_scores.csv"
    )

    combined_output_path = (
        OUTPUT_ROOT
        / "ambf_baseline_scores.csv"
    )

    train_output.to_csv(
        train_output_path,
        index=False,
    )

    validation_output.to_csv(
        validation_output_path,
        index=False,
    )

    combined_output = pd.concat(
        [
            train_output,
            validation_output,
        ],
        ignore_index=True,
    )

    combined_output.to_csv(
        combined_output_path,
        index=False,
    )

    # -----------------------------------------------------------------
    # Save model summary
    # -----------------------------------------------------------------

    save_model_summary(
        models,
        baselines,
        train_dataframe,
        validation_dataframe,
    )

    # -----------------------------------------------------------------
    # Validation summary
    # -----------------------------------------------------------------

    print(
        "\nAMBF deviation summary:"
    )

    print(
        "  Training:"
    )

    print(
        train_output[
            "ambf_raw_deviation"
        ].describe()
    )

    print(
        "\n  Validation:"
    )

    print(
        validation_output[
            "ambf_raw_deviation"
        ].describe()
    )

    print(
        "\nValidation AMBF percentile summary:"
    )

    print(
        validation_output[
            "ambf_reference_percentile"
        ].describe()
    )

    # -----------------------------------------------------------------
    # Condition-level validation
    # -----------------------------------------------------------------

    print(
        "\nValidation deviation by operating condition:"
    )

    condition_validation = (
        validation_output.groupby(
            "operating_condition"
        )[
            "ambf_reference_percentile"
        ]
        .agg(
            [
                "count",
                "mean",
                "median",
                "max",
            ]
        )
    )

    print(
        condition_validation
    )

    # -----------------------------------------------------------------
    # Completion
    # -----------------------------------------------------------------

    print(
        "\n" + "=" * 80
    )

    print(
        "AMBF HEALTHY BASELINE CREATED"
    )

    print(
        "=" * 80
    )

    print(
        "\nOutputs:"
    )

    print(
        f"  {train_output_path}"
    )

    print(
        f"  {validation_output_path}"
    )

    print(
        f"  {combined_output_path}"
    )

    print(
        f"  {OUTPUT_ROOT / 'ambf_baseline_summary.json'}"
    )


if __name__ == "__main__":
    main()