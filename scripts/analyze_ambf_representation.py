from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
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
    / "ambf_representation"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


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
# Feature groups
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


def validate_feature_groups(
    feature_columns: list[str],
) -> None:
    """
    Ensure the manually defined AMBF modality groups
    exactly cover the engineered feature space.
    """

    grouped_features = [
        feature
        for features in FEATURE_GROUPS.values()
        for feature in features
    ]

    duplicates = [
        feature
        for feature in set(grouped_features)
        if grouped_features.count(feature) > 1
    ]

    missing = sorted(
        set(feature_columns)
        - set(grouped_features)
    )

    unexpected = sorted(
        set(grouped_features)
        - set(feature_columns)
    )

    if duplicates:
        raise ValueError(
            f"Feature assigned to multiple groups: "
            f"{duplicates}"
        )

    if missing:
        raise ValueError(
            f"Features missing from AMBF modality groups: "
            f"{missing}"
        )

    if unexpected:
        raise ValueError(
            f"Unknown features in AMBF modality groups: "
            f"{unexpected}"
        )


def calculate_redundancy_pairs(
    dataframe: pd.DataFrame,
    feature_columns: list[str],
    threshold: float = 0.98,
) -> pd.DataFrame:
    """
    Identify highly correlated feature pairs.

    Absolute Pearson correlation is used because both strong
    positive and strong negative relationships represent
    potential redundancy.
    """

    correlation = dataframe[
        feature_columns
    ].corr()

    records = []

    for i, feature_a in enumerate(
        feature_columns
    ):

        for feature_b in feature_columns[
            i + 1:
        ]:

            value = float(
                correlation.loc[
                    feature_a,
                    feature_b,
                ]
            )

            if abs(value) >= threshold:

                records.append(
                    {
                        "feature_a": feature_a,
                        "feature_b": feature_b,
                        "correlation": value,
                        "absolute_correlation": abs(
                            value
                        ),
                    }
                )

    result = pd.DataFrame(
        records
    )

    if not result.empty:

        result = result.sort_values(
            "absolute_correlation",
            ascending=False,
        )

    return result


def calculate_group_statistics(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Summarize the contribution of each physical modality.
    """

    records = []

    for group_name, features in (
        FEATURE_GROUPS.items()
    ):

        group_values = dataframe[
            features
        ]

        records.append(
            {
                "feature_group": group_name,
                "feature_count": len(features),
                "mean_absolute_correlation": (
                    group_values
                    .corr()
                    .abs()
                    .where(
                        ~np.eye(
                            len(features),
                            dtype=bool,
                        )
                    )
                    .stack()
                    .mean()
                ),
            }
        )

    return pd.DataFrame(records)


def run_pca(
    dataframe: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    """
    Standardize the behavioural feature space and perform PCA.

    PCA is used as an analytical diagnostic, not as an automatic
    replacement for the AMBF representation.
    """

    X = dataframe[
        feature_columns
    ].to_numpy(
        dtype=float
    )

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(
        X
    )

    pca = PCA()

    X_pca = pca.fit_transform(
        X_scaled
    )

    explained_variance = pd.DataFrame(
        {
            "component": [
                f"PC{i + 1}"
                for i in range(
                    len(feature_columns)
                )
            ],
            "explained_variance_ratio": (
                pca.explained_variance_ratio_
            ),
            "cumulative_explained_variance": (
                np.cumsum(
                    pca.explained_variance_ratio_
                )
            ),
        }
    )

    loadings = pd.DataFrame(
        pca.components_.T,
        index=feature_columns,
        columns=[
            f"PC{i + 1}"
            for i in range(
                len(feature_columns)
            )
        ],
    )

    return (
        explained_variance,
        loadings,
    )


def calculate_feature_variance(
    dataframe: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """
    Calculate variance and standard deviation before
    normalization.
    """

    records = []

    for feature in feature_columns:

        values = dataframe[
            feature
        ].to_numpy(
            dtype=float
        )

        records.append(
            {
                "feature": feature,
                "mean": float(
                    np.mean(values)
                ),
                "std": float(
                    np.std(
                        values,
                        ddof=1,
                    )
                ),
                "variance": float(
                    np.var(
                        values,
                        ddof=1,
                    )
                ),
                "minimum": float(
                    np.min(values)
                ),
                "maximum": float(
                    np.max(values)
                ),
            }
        )

    return pd.DataFrame(
        records
    ).sort_values(
        "variance",
        ascending=False,
    )


def calculate_group_pca(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """
    Run PCA independently within each physical modality.

    This helps determine whether each modality contains
    meaningful internal redundancy.
    """

    records = []

    for group_name, features in (
        FEATURE_GROUPS.items()
    ):

        X = dataframe[
            features
        ].to_numpy(
            dtype=float
        )

        scaler = StandardScaler()

        X_scaled = scaler.fit_transform(
            X
        )

        pca = PCA()

        pca.fit(
            X_scaled
        )

        cumulative = np.cumsum(
            pca.explained_variance_ratio_
        )

        components_90 = int(
            np.argmax(
                cumulative >= 0.90
            )
            + 1
        )

        components_95 = int(
            np.argmax(
                cumulative >= 0.95
            )
            + 1
        )

        records.append(
            {
                "feature_group": group_name,
                "original_features": len(
                    features
                ),
                "components_for_90_percent": (
                    components_90
                ),
                "components_for_95_percent": (
                    components_95
                ),
            }
        )

    return pd.DataFrame(
        records
    )


def main() -> None:

    print("=" * 80)
    print(
        "UNICORTEX AMBF FEATURE REPRESENTATION STUDY"
    )
    print("=" * 80)

    # -----------------------------------------------------------------
    # Load dataset
    # -----------------------------------------------------------------

    if not DATASET_PATH.exists():

        raise FileNotFoundError(
            f"Dataset not found: "
            f"{DATASET_PATH}"
        )

    dataframe = pd.read_parquet(
        DATASET_PATH
    )

    feature_columns = [
        column
        for column in dataframe.columns
        if column not in IDENTITY_COLUMNS
    ]

    print(
        f"\nDataset shape: "
        f"{dataframe.shape}"
    )

    print(
        f"Behavioural features: "
        f"{len(feature_columns)}"
    )

    # -----------------------------------------------------------------
    # Validate modality representation
    # -----------------------------------------------------------------

    validate_feature_groups(
        feature_columns
    )

    print(
        "\nAMBF modality groups:"
    )

    for group_name, features in (
        FEATURE_GROUPS.items()
    ):

        print(
            f"  {group_name:<12} "
            f"{len(features)} features"
        )

    # -----------------------------------------------------------------
    # Feature variance
    # -----------------------------------------------------------------

    print(
        "\nCalculating feature variance..."
    )

    variance = calculate_feature_variance(
        dataframe,
        feature_columns,
    )

    variance_path = (
        OUTPUT_ROOT
        / "feature_variance.csv"
    )

    variance.to_csv(
        variance_path,
        index=False,
    )

    # -----------------------------------------------------------------
    # High-correlation pairs
    # -----------------------------------------------------------------

    print(
        "Finding highly correlated feature pairs..."
    )

    redundancy = calculate_redundancy_pairs(
        dataframe,
        feature_columns,
        threshold=0.98,
    )

    redundancy_path = (
        OUTPUT_ROOT
        / "high_correlation_pairs.csv"
    )

    redundancy.to_csv(
        redundancy_path,
        index=False,
    )

    # -----------------------------------------------------------------
    # Group statistics
    # -----------------------------------------------------------------

    print(
        "Calculating modality statistics..."
    )

    group_statistics = (
        calculate_group_statistics(
            dataframe
        )
    )

    group_statistics_path = (
        OUTPUT_ROOT
        / "modality_statistics.csv"
    )

    group_statistics.to_csv(
        group_statistics_path,
        index=False,
    )

    # -----------------------------------------------------------------
    # PCA
    # -----------------------------------------------------------------

    print(
        "Running PCA on standardized feature space..."
    )

    (
        explained_variance,
        loadings,
    ) = run_pca(
        dataframe,
        feature_columns,
    )

    explained_variance_path = (
        OUTPUT_ROOT
        / "pca_explained_variance.csv"
    )

    explained_variance.to_csv(
        explained_variance_path,
        index=False,
    )

    loadings_path = (
        OUTPUT_ROOT
        / "pca_loadings.csv"
    )

    loadings.to_csv(
        loadings_path
    )

    # -----------------------------------------------------------------
    # Modality-specific PCA
    # -----------------------------------------------------------------

    print(
        "Running modality-specific PCA..."
    )

    group_pca = calculate_group_pca(
        dataframe
    )

    group_pca_path = (
        OUTPUT_ROOT
        / "modality_pca_summary.csv"
    )

    group_pca.to_csv(
        group_pca_path,
        index=False,
    )

    # -----------------------------------------------------------------
    # Print redundancy findings
    # -----------------------------------------------------------------

    print(
        "\nHighly correlated feature pairs "
        "(|r| >= 0.98):"
    )

    if redundancy.empty:

        print(
            "  None found."
        )

    else:

        print(
            redundancy.head(20).to_string(
                index=False
            )
        )

    # -----------------------------------------------------------------
    # Print PCA findings
    # -----------------------------------------------------------------

    print(
        "\nPCA explained variance:"
    )

    print(
        explained_variance.head(
            15
        ).to_string(
            index=False
        )
    )

    # -----------------------------------------------------------------
    # Determine PCA dimensionality thresholds
    # -----------------------------------------------------------------

    cumulative = (
        explained_variance[
            "cumulative_explained_variance"
        ].to_numpy()
    )

    components_90 = int(
        np.argmax(
            cumulative >= 0.90
        )
        + 1
    )

    components_95 = int(
        np.argmax(
            cumulative >= 0.95
        )
        + 1
    )

    print(
        "\nGlobal representation:"
    )

    print(
        f"  Components for 90% variance: "
        f"{components_90}"
    )

    print(
        f"  Components for 95% variance: "
        f"{components_95}"
    )

    # -----------------------------------------------------------------
    # Print modality PCA
    # -----------------------------------------------------------------

    print(
        "\nModality-specific representation:"
    )

    print(
        group_pca.to_string(
            index=False
        )
    )

    # -----------------------------------------------------------------
    # Print strongest feature loadings
    # -----------------------------------------------------------------

    print(
        "\nStrongest absolute loadings "
        "for first five principal components:"
    )

    for component in [
        "PC1",
        "PC2",
        "PC3",
        "PC4",
        "PC5",
    ]:

        if component not in loadings.columns:
            continue

        strongest = (
            loadings[
                component
            ]
            .abs()
            .sort_values(
                ascending=False
            )
            .head(5)
        )

        print(
            f"\n{component}:"
        )

        for feature in strongest.index:

            loading = float(
                loadings.loc[
                    feature,
                    component,
                ]
            )

            print(
                f"  {feature:<45}"
                f"{loading: .6f}"
            )

    # -----------------------------------------------------------------
    # Completion
    # -----------------------------------------------------------------

    print(
        "\n" + "=" * 80
    )

    print(
        "AMBF REPRESENTATION STUDY COMPLETE"
    )

    print(
        "=" * 80
    )

    print(
        "\nOutputs:"
    )

    print(
        f"  {variance_path}"
    )

    print(
        f"  {redundancy_path}"
    )

    print(
        f"  {group_statistics_path}"
    )

    print(
        f"  {explained_variance_path}"
    )

    print(
        f"  {loadings_path}"
    )

    print(
        f"  {group_pca_path}"
    )


if __name__ == "__main__":
    main()