from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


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
    / "behavioural_analysis"
)

PLOTS_ROOT = OUTPUT_ROOT / "plots"

DISTRIBUTION_ROOT = (
    PLOTS_ROOT / "feature_distributions"
)

CONDITION_ROOT = (
    PLOTS_ROOT / "condition_comparison"
)


# ---------------------------------------------------------------------
# Output directories
# ---------------------------------------------------------------------

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

DISTRIBUTION_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

CONDITION_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


# ---------------------------------------------------------------------
# Dataset identity/context columns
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
# Feature summary
# ---------------------------------------------------------------------

def save_feature_summary(
    dataframe: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """
    Generate descriptive statistics and data-quality information
    for all behavioural features.
    """

    summary = dataframe[
        feature_columns
    ].describe().T

    summary[
        "missing_count"
    ] = dataframe[
        feature_columns
    ].isna().sum()

    summary[
        "nonfinite_count"
    ] = 0

    for feature in feature_columns:

        values = dataframe[
            feature
        ].to_numpy(dtype=float)

        summary.loc[
            feature,
            "nonfinite_count",
        ] = int(
            (~np.isfinite(values)).sum()
        )

    summary[
        "unique_values"
    ] = dataframe[
        feature_columns
    ].nunique()

    return summary


# ---------------------------------------------------------------------
# Operating-condition statistics
# ---------------------------------------------------------------------

def save_condition_statistics(
    dataframe: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """
    Calculate feature statistics separately for each
    operating condition.
    """

    grouped = dataframe.groupby(
        "operating_condition"
    )[feature_columns]

    statistics = grouped.agg(
        [
            "mean",
            "std",
            "min",
            "max",
        ]
    )

    return statistics


# ---------------------------------------------------------------------
# Operating-condition effect analysis
# ---------------------------------------------------------------------

def calculate_condition_effects(
    dataframe: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """
    Estimate how strongly each feature varies between
    operating conditions.

    The normalized condition effect is:

        between-condition standard deviation
        -----------------------------------
             overall feature standard deviation
    """

    records = []

    overall_mean = dataframe[
        feature_columns
    ].mean()

    overall_std = dataframe[
        feature_columns
    ].std()

    for feature in feature_columns:

        feature_values = dataframe[
            feature
        ]

        condition_means = (
            dataframe.groupby(
                "operating_condition"
            )[feature]
            .mean()
        )

        between_condition_std = float(
            condition_means.std()
        )

        total_std = float(
            feature_values.std()
        )

        if total_std > 0:

            normalized_effect = (
                between_condition_std
                / total_std
            )

        else:

            normalized_effect = 0.0

        records.append(
            {
                "feature": feature,

                "overall_mean": float(
                    overall_mean[feature]
                ),

                "overall_std": float(
                    overall_std[feature]
                ),

                "between_condition_std": (
                    between_condition_std
                ),

                "normalized_condition_effect": (
                    normalized_effect
                ),

                "condition_min": float(
                    condition_means.min()
                ),

                "condition_max": float(
                    condition_means.max()
                ),
            }
        )

    return pd.DataFrame(
        records
    ).sort_values(
        "normalized_condition_effect",
        ascending=False,
    )


# ---------------------------------------------------------------------
# Correlation analysis
# ---------------------------------------------------------------------

def save_correlation_matrix(
    dataframe: pd.DataFrame,
    feature_columns: list[str],
) -> pd.DataFrame:
    """
    Calculate the Pearson correlation matrix
    across behavioural features.
    """

    return dataframe[
        feature_columns
    ].corr()


# ---------------------------------------------------------------------
# Correlation heatmap
# ---------------------------------------------------------------------

def create_correlation_plot(
    correlation: pd.DataFrame,
) -> None:
    """
    Create a correlation heatmap for the behavioural
    feature space.
    """

    figure_size = max(
        10,
        min(
            20,
            len(correlation) * 0.45,
        ),
    )

    plt.figure(
        figsize=(
            figure_size,
            figure_size,
        )
    )

    plt.imshow(
        correlation,
        aspect="auto",
        interpolation="nearest",
    )

    plt.colorbar(
        label="Pearson correlation"
    )

    plt.xticks(
        range(len(correlation.columns)),
        correlation.columns,
        rotation=90,
        fontsize=6,
    )

    plt.yticks(
        range(len(correlation.index)),
        correlation.index,
        fontsize=6,
    )

    plt.title(
        "UniCortex Behavioural Feature Correlation"
    )

    plt.tight_layout()

    plt.savefig(
        PLOTS_ROOT
        / "correlation_heatmap.png",
        dpi=200,
    )

    plt.close()


# ---------------------------------------------------------------------
# Feature distributions
# ---------------------------------------------------------------------

def create_feature_distributions(
    dataframe: pd.DataFrame,
    feature_columns: list[str],
) -> None:
    """
    Create one histogram for every behavioural feature.
    """

    for feature in feature_columns:

        plt.figure(
            figsize=(8, 5)
        )

        plt.hist(
            dataframe[feature],
            bins=30,
        )

        plt.xlabel(feature)
        plt.ylabel("Window count")

        plt.title(
            f"Distribution: {feature}"
        )

        plt.tight_layout()

        output_path = (
            DISTRIBUTION_ROOT
            / f"{feature}.png"
        )

        plt.savefig(
            output_path,
            dpi=150,
        )

        plt.close()


# ---------------------------------------------------------------------
# Operating-condition comparison plots
# ---------------------------------------------------------------------

def create_condition_comparisons(
    dataframe: pd.DataFrame,
    feature_columns: list[str],
) -> None:
    """
    Create boxplots showing how every behavioural feature
    differs across operating conditions.
    """

    conditions = sorted(
        dataframe[
            "operating_condition"
        ].unique()
    )

    for feature in feature_columns:

        values = []

        labels = []

        for condition in conditions:

            condition_values = (
                dataframe.loc[
                    dataframe[
                        "operating_condition"
                    ]
                    == condition,
                    feature,
                ]
            )

            values.append(
                condition_values.to_numpy()
            )

            labels.append(
                condition
            )

        plt.figure(
            figsize=(9, 5)
        )

        # Matplotlib compatibility:
        # newer versions use tick_labels instead of labels.
        plt.boxplot(
            values,
            tick_labels=labels,
        )

        plt.xlabel(
            "Operating condition"
        )

        plt.ylabel(feature)

        plt.title(
            f"{feature} by operating condition"
        )

        plt.xticks(
            rotation=25
        )

        plt.tight_layout()

        output_path = (
            CONDITION_ROOT
            / f"{feature}_by_condition.png"
        )

        plt.savefig(
            output_path,
            dpi=150,
        )

        plt.close()


# ---------------------------------------------------------------------
# Main analysis pipeline
# ---------------------------------------------------------------------

def main() -> None:

    print("=" * 80)

    print(
        "UNICORTEX BEHAVIOURAL DATASET ANALYSIS"
    )

    print("=" * 80)

    # -------------------------------------------------------------
    # Load dataset
    # -------------------------------------------------------------

    if not DATASET_PATH.exists():

        raise FileNotFoundError(
            f"Dataset not found: "
            f"{DATASET_PATH}"
        )

    dataframe = pd.read_parquet(
        DATASET_PATH
    )

    # -------------------------------------------------------------
    # Identify behavioural features
    # -------------------------------------------------------------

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
        f"Behavioural feature count: "
        f"{len(feature_columns)}"
    )

    print(
        "\nOperating conditions:"
    )

    print(
        dataframe[
            "operating_condition"
        ]
        .value_counts()
        .sort_index()
    )

    # -------------------------------------------------------------
    # Feature summary
    # -------------------------------------------------------------

    print(
        "\nGenerating feature summary..."
    )

    feature_summary = (
        save_feature_summary(
            dataframe,
            feature_columns,
        )
    )

    feature_summary_path = (
        OUTPUT_ROOT
        / "feature_summary.csv"
    )

    feature_summary.to_csv(
        feature_summary_path
    )

    # -------------------------------------------------------------
    # Condition statistics
    # -------------------------------------------------------------

    print(
        "Generating condition statistics..."
    )

    condition_statistics = (
        save_condition_statistics(
            dataframe,
            feature_columns,
        )
    )

    condition_statistics_path = (
        OUTPUT_ROOT
        / "condition_statistics.csv"
    )

    condition_statistics.to_csv(
        condition_statistics_path
    )

    # -------------------------------------------------------------
    # Condition effects
    # -------------------------------------------------------------

    print(
        "Calculating condition effects..."
    )

    condition_effects = (
        calculate_condition_effects(
            dataframe,
            feature_columns,
        )
    )

    condition_effects_path = (
        OUTPUT_ROOT
        / "condition_feature_effects.csv"
    )

    condition_effects.to_csv(
        condition_effects_path,
        index=False,
    )

    # -------------------------------------------------------------
    # Correlation matrix
    # -------------------------------------------------------------

    print(
        "Calculating feature correlations..."
    )

    correlation = (
        save_correlation_matrix(
            dataframe,
            feature_columns,
        )
    )

    correlation_path = (
        OUTPUT_ROOT
        / "correlation_matrix.csv"
    )

    correlation.to_csv(
        correlation_path
    )

    # -------------------------------------------------------------
    # Feature distribution plots
    # -------------------------------------------------------------

    print(
        "Generating feature distributions..."
    )

    create_feature_distributions(
        dataframe,
        feature_columns,
    )

    # -------------------------------------------------------------
    # Operating-condition comparison plots
    # -------------------------------------------------------------

    print(
        "Generating condition comparison plots..."
    )

    create_condition_comparisons(
        dataframe,
        feature_columns,
    )

    # -------------------------------------------------------------
    # Correlation heatmap
    # -------------------------------------------------------------

    print(
        "Generating correlation heatmap..."
    )

    create_correlation_plot(
        correlation
    )

    # -------------------------------------------------------------
    # Key findings
    # -------------------------------------------------------------

    print(
        "\nTop features by operating-condition effect:"
    )

    print(
        condition_effects[
            [
                "feature",
                "normalized_condition_effect",
            ]
        ]
        .head(10)
        .to_string(
            index=False
        )
    )

    # -------------------------------------------------------------
    # Highly correlated feature pairs
    # -------------------------------------------------------------

    print(
        "\nMost highly correlated feature pairs:"
    )

    upper_triangle = (
        correlation.where(
            np.triu(
                np.ones(
                    correlation.shape,
                    dtype=bool,
                ),
                k=1,
            )
        )
    )

    correlation_pairs = (
        upper_triangle
        .stack()
        .sort_values(
            key=lambda values: np.abs(values),
            ascending=False,
        )
    )

    print(
        correlation_pairs.head(15)
    )

    # -------------------------------------------------------------
    # Completion summary
    # -------------------------------------------------------------

    print(
        "\n" + "=" * 80
    )

    print(
        "BEHAVIOURAL ANALYSIS COMPLETE"
    )

    print(
        "=" * 80
    )

    print(
        f"\nOutput directory:"
        f"\n{OUTPUT_ROOT}"
    )

    print(
        "\nGenerated files:"
    )

    print(
        f"  {feature_summary_path}"
    )

    print(
        f"  {condition_statistics_path}"
    )

    print(
        f"  {condition_effects_path}"
    )

    print(
        f"  {correlation_path}"
    )

    print(
        f"  {PLOTS_ROOT / 'correlation_heatmap.png'}"
    )


if __name__ == "__main__":
    main()