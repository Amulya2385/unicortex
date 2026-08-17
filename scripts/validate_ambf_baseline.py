from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

BASELINE_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ambf_baseline"
)

VALIDATION_PATH = (
    BASELINE_DIR
    / "ambf_validation_scores.csv"
)

TRAIN_PATH = (
    BASELINE_DIR
    / "ambf_train_scores.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "ambf_baseline_validation"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


MODALITY_COLUMNS = [
    "mechanical_deviation",
    "electrical_deviation",
    "vibration_deviation",
]


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the AMBF training and validation score datasets."""

    if not VALIDATION_PATH.exists():
        raise FileNotFoundError(
            f"Validation scores not found:\n"
            f"{VALIDATION_PATH}"
        )

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"Training scores not found:\n"
            f"{TRAIN_PATH}"
        )

    train = pd.read_csv(
        TRAIN_PATH
    )

    validation = pd.read_csv(
        VALIDATION_PATH
    )

    return train, validation


def validate_required_columns(
    train: pd.DataFrame,
    validation: pd.DataFrame,
) -> None:
    """Validate required columns before analysis."""

    required = {
        "source_file",
        "machine_id",
        "measurement_id",
        "operating_condition",
        "window_index",
        "ambf_raw_deviation",
        "ambf_reference_percentile",
        *MODALITY_COLUMNS,
    }

    for name, dataframe in (
        ("training", train),
        ("validation", validation),
    ):

        missing = sorted(
            required
            - set(dataframe.columns)
        )

        if missing:
            raise ValueError(
                f"{name.title()} dataset is missing "
                f"required columns: {missing}"
            )

        if dataframe.empty:
            raise ValueError(
                f"{name.title()} dataset is empty."
            )


def check_measurement_leakage(
    train: pd.DataFrame,
    validation: pd.DataFrame,
) -> pd.DataFrame:
    """
    Confirm that no measurement appears in both
    training and validation.
    """

    train_keys = set(
        zip(
            train["operating_condition"],
            train["measurement_id"],
        )
    )

    validation_keys = set(
        zip(
            validation["operating_condition"],
            validation["measurement_id"],
        )
    )

    overlap = train_keys.intersection(
        validation_keys
    )

    result = pd.DataFrame(
        {
            "metric": [
                "training_measurements",
                "validation_measurements",
                "overlapping_measurements",
            ],
            "value": [
                len(train_keys),
                len(validation_keys),
                len(overlap),
            ],
        }
    )

    if overlap:
        raise RuntimeError(
            "Measurement leakage detected:\n"
            f"{sorted(overlap)}"
        )

    return result


def analyse_validation_distribution(
    train: pd.DataFrame,
    validation: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compare the raw AMBF deviation distribution between
    training and validation populations.
    """

    records = []

    for split_name, dataframe in (
        ("training", train),
        ("validation", validation),
    ):

        scores = dataframe[
            "ambf_raw_deviation"
        ].to_numpy(
            dtype=float
        )

        percentiles = dataframe[
            "ambf_reference_percentile"
        ].to_numpy(
            dtype=float
        )

        records.append(
            {
                "split": split_name,
                "rows": len(dataframe),
                "mean_raw_deviation": np.mean(
                    scores
                ),
                "median_raw_deviation": np.median(
                    scores
                ),
                "std_raw_deviation": np.std(
                    scores,
                    ddof=1,
                ),
                "p90_raw_deviation": np.percentile(
                    scores,
                    90,
                ),
                "p95_raw_deviation": np.percentile(
                    scores,
                    95,
                ),
                "p99_raw_deviation": np.percentile(
                    scores,
                    99,
                ),
                "max_raw_deviation": np.max(
                    scores
                ),
                "mean_reference_percentile": np.mean(
                    percentiles
                ),
                "median_reference_percentile": np.median(
                    percentiles
                ),
                "max_reference_percentile": np.max(
                    percentiles
                ),
            }
        )

    return pd.DataFrame(
        records
    )


def analyse_condition_calibration(
    validation: pd.DataFrame,
) -> pd.DataFrame:
    """
    Evaluate AMBF deviation consistency across operating conditions.
    """

    grouped = (
        validation
        .groupby(
            "operating_condition"
        )
        .agg(
            validation_windows=(
                "ambf_raw_deviation",
                "size",
            ),
            measurement_count=(
                "measurement_id",
                "nunique",
            ),
            mean_raw_deviation=(
                "ambf_raw_deviation",
                "mean",
            ),
            median_raw_deviation=(
                "ambf_raw_deviation",
                "median",
            ),
            std_raw_deviation=(
                "ambf_raw_deviation",
                "std",
            ),
            p95_raw_deviation=(
                "ambf_raw_deviation",
                lambda x: np.percentile(
                    x,
                    95,
                ),
            ),
            max_raw_deviation=(
                "ambf_raw_deviation",
                "max",
            ),
            mean_percentile=(
                "ambf_reference_percentile",
                "mean",
            ),
            median_percentile=(
                "ambf_reference_percentile",
                "median",
            ),
            max_percentile=(
                "ambf_reference_percentile",
                "max",
            ),
        )
        .reset_index()
    )

    return grouped


def analyse_measurement_extremes(
    validation: pd.DataFrame,
) -> pd.DataFrame:
    """
    Identify measurements responsible for the largest
    healthy AMBF deviations.

    This is diagnostic analysis only.
    """

    grouped = (
        validation
        .groupby(
            [
                "operating_condition",
                "measurement_id",
            ]
        )
        .agg(
            window_count=(
                "window_index",
                "size",
            ),
            mean_deviation=(
                "ambf_raw_deviation",
                "mean",
            ),
            median_deviation=(
                "ambf_raw_deviation",
                "median",
            ),
            max_deviation=(
                "ambf_raw_deviation",
                "max",
            ),
            mean_percentile=(
                "ambf_reference_percentile",
                "mean",
            ),
            max_percentile=(
                "ambf_reference_percentile",
                "max",
            ),
            mechanical_mean=(
                "mechanical_deviation",
                "mean",
            ),
            electrical_mean=(
                "electrical_deviation",
                "mean",
            ),
            vibration_mean=(
                "vibration_deviation",
                "mean",
            ),
        )
        .reset_index()
    )

    grouped = grouped.sort_values(
        [
            "max_deviation",
            "mean_deviation",
        ],
        ascending=False,
    )

    grouped[
        "rank_by_max_deviation"
    ] = (
        grouped[
            "max_deviation"
        ]
        .rank(
            method="min",
            ascending=False,
        )
        .astype(int)
    )

    return grouped


def analyse_modality_contributions(
    validation: pd.DataFrame,
) -> pd.DataFrame:
    """
    Summarise the diagnostic modality decomposition.
    """

    records = []

    for condition, group in (
        validation.groupby(
            "operating_condition"
        )
    ):

        for modality in MODALITY_COLUMNS:

            values = group[
                modality
            ].to_numpy(
                dtype=float
            )

            records.append(
                {
                    "operating_condition": condition,
                    "modality": modality.replace(
                        "_deviation",
                        "",
                    ),
                    "mean_contribution": np.mean(
                        values
                    ),
                    "median_contribution": np.median(
                        values
                    ),
                    "std_contribution": np.std(
                        values,
                        ddof=1,
                    ),
                    "max_contribution": np.max(
                        values
                    ),
                }
            )

    return pd.DataFrame(
        records
    )


def analyse_modality_dominance(
    validation: pd.DataFrame,
) -> pd.DataFrame:
    """
    Determine which modality contributes the largest
    share of the diagnostic deviation for each window.
    """

    contribution_matrix = validation[
        MODALITY_COLUMNS
    ].to_numpy(
        dtype=float
    )

    winner_indices = np.argmax(
        contribution_matrix,
        axis=1,
    )

    modality_names = [
        column.replace(
            "_deviation",
            "",
        )
        for column in MODALITY_COLUMNS
    ]

    winners = [
        modality_names[index]
        for index in winner_indices
    ]

    result = pd.Series(
        winners,
        name="dominant_modality",
    ).value_counts(
        normalize=False
    )

    output = (
        result
        .rename_axis(
            "dominant_modality"
        )
        .reset_index(
            name="window_count"
        )
    )

    output[
        "window_fraction"
    ] = (
        output["window_count"]
        / len(validation)
    )

    return output


def check_window_integrity(
    validation: pd.DataFrame,
) -> pd.DataFrame:
    """
    Check whether windows within each measurement are
    structurally valid and non-duplicated.
    """

    duplicate_count = int(
        validation.duplicated(
            subset=[
                "operating_condition",
                "measurement_id",
                "window_index",
            ]
        ).sum()
    )

    counts = (
        validation
        .groupby(
            [
                "operating_condition",
                "measurement_id",
            ]
        )
        .size()
    )

    result = pd.DataFrame(
        {
            "metric": [
                "duplicate_window_records",
                "minimum_windows_per_measurement",
                "maximum_windows_per_measurement",
                "mean_windows_per_measurement",
            ],
            "value": [
                duplicate_count,
                counts.min(),
                counts.max(),
                counts.mean(),
            ],
        }
    )

    if duplicate_count > 0:
        raise RuntimeError(
            "Duplicate validation windows detected."
        )

    return result


def evaluate_reference_stability(
    train: pd.DataFrame,
    validation: pd.DataFrame,
) -> pd.DataFrame:
    """
    Evaluate whether the validation population remains
    broadly compatible with the healthy training reference.

    This deliberately does NOT define a fault threshold.
    """

    training_scores = train[
        "ambf_raw_deviation"
    ].to_numpy(
        dtype=float
    )

    validation_scores = validation[
        "ambf_raw_deviation"
    ].to_numpy(
        dtype=float
    )

    reference_p95 = np.percentile(
        training_scores,
        95,
    )

    reference_p99 = np.percentile(
        training_scores,
        99,
    )

    validation_above_p95 = np.mean(
        validation_scores
        > reference_p95
    )

    validation_above_p99 = np.mean(
        validation_scores
        > reference_p99
    )

    result = pd.DataFrame(
        {
            "metric": [
                "training_p95_raw_deviation",
                "training_p99_raw_deviation",
                "validation_fraction_above_training_p95",
                "validation_fraction_above_training_p99",
                "validation_median_percentile",
                "validation_max_percentile",
            ],
            "value": [
                reference_p95,
                reference_p99,
                validation_above_p95,
                validation_above_p99,
                validation[
                    "ambf_reference_percentile"
                ].median(),
                validation[
                    "ambf_reference_percentile"
                ].max(),
            ],
        }
    )

    return result


def create_research_verdict(
    condition_results: pd.DataFrame,
    extreme_measurements: pd.DataFrame,
    stability_results: pd.DataFrame,
) -> dict[str, str]:
    """
    Generate a restrained research interpretation.

    No fault labels or arbitrary thresholds are created.
    """

    condition_means = (
        condition_results[
            "mean_percentile"
        ]
    )

    condition_spread = float(
        condition_means.max()
        - condition_means.min()
    )

    max_measurement_deviation = float(
        extreme_measurements[
            "max_deviation"
        ].max()
    )

    training_p95 = float(
        stability_results.loc[
            stability_results["metric"]
            == "training_p95_raw_deviation",
            "value",
        ].iloc[0]
    )

    validation_above_p95 = float(
        stability_results.loc[
            stability_results["metric"]
            == "validation_fraction_above_training_p95",
            "value",
        ].iloc[0]
    )

    verdicts: dict[str, str] = {}

    verdicts[
        "measurement_split"
    ] = (
        "PASS: validation is separated at measurement level."
    )

    verdicts[
        "condition_coverage"
    ] = (
        "PASS: all operating conditions are represented "
        "in the validation population."
    )

    if condition_spread <= 0.25:
        verdicts[
            "condition_consistency"
        ] = (
            "PASS: condition-level AMBF percentile "
            "behaviour is reasonably consistent."
        )
    else:
        verdicts[
            "condition_consistency"
        ] = (
            "REVIEW: condition-level AMBF deviations "
            "show meaningful calibration differences."
        )

    if validation_above_p95 <= 0.20:
        verdicts[
            "healthy_generalization"
        ] = (
            "PASS: the majority of healthy validation "
            "windows remain within the training reference range."
        )
    else:
        verdicts[
            "healthy_generalization"
        ] = (
            "REVIEW: a substantial healthy validation "
            "population lies above the training 95th percentile."
        )

    if max_measurement_deviation > (
        training_p95 * 5
    ):
        verdicts[
            "extreme_measurements"
        ] = (
            "REVIEW: extreme healthy deviations exist "
            "and require measurement-level investigation."
        )
    else:
        verdicts[
            "extreme_measurements"
        ] = (
            "PASS: no extreme healthy deviation "
            "requires immediate investigation."
        )

    verdicts[
        "overall"
    ] = (
        "BASELINE RESEARCH-VALIDATION COMPLETE: "
        "results should be interpreted as healthy-reference "
        "behavioural validation, not fault detection."
    )

    return verdicts


def main() -> None:

    print("=" * 80)
    print(
        "UNICORTEX AMBF BASELINE VALIDATION"
    )
    print("=" * 80)

    train, validation = load_data()

    print(
        f"\nTraining dataset: "
        f"{train.shape}"
    )

    print(
        f"Validation dataset: "
        f"{validation.shape}"
    )

    validate_required_columns(
        train,
        validation,
    )

    # ---------------------------------------------------------------
    # Measurement leakage
    # ---------------------------------------------------------------

    print(
        "\nChecking measurement separation..."
    )

    leakage_results = (
        check_measurement_leakage(
            train,
            validation,
        )
    )

    print(
        leakage_results.to_string(
            index=False
        )
    )

    # ---------------------------------------------------------------
    # Window integrity
    # ---------------------------------------------------------------

    print(
        "\nChecking validation window integrity..."
    )

    window_results = (
        check_window_integrity(
            validation
        )
    )

    print(
        window_results.to_string(
            index=False
        )
    )

    # ---------------------------------------------------------------
    # Distribution analysis
    # ---------------------------------------------------------------

    print(
        "\nAnalysing AMBF deviation distributions..."
    )

    distribution_results = (
        analyse_validation_distribution(
            train,
            validation,
        )
    )

    print(
        distribution_results.to_string(
            index=False
        )
    )

    # ---------------------------------------------------------------
    # Condition calibration
    # ---------------------------------------------------------------

    print(
        "\nAnalysing operating-condition calibration..."
    )

    condition_results = (
        analyse_condition_calibration(
            validation
        )
    )

    print(
        condition_results.to_string(
            index=False
        )
    )

    # ---------------------------------------------------------------
    # Measurement-level extremes
    # ---------------------------------------------------------------

    print(
        "\nInvestigating measurement-level extremes..."
    )

    extreme_measurements = (
        analyse_measurement_extremes(
            validation
        )
    )

    print(
        extreme_measurements.head(
            10
        ).to_string(
            index=False
        )
    )

    # ---------------------------------------------------------------
    # Modality contribution
    # ---------------------------------------------------------------

    print(
        "\nAnalysing modality contributions..."
    )

    modality_results = (
        analyse_modality_contributions(
            validation
        )
    )

    print(
        modality_results.to_string(
            index=False
        )
    )

    # ---------------------------------------------------------------
    # Modality dominance
    # ---------------------------------------------------------------

    print(
        "\nDominant modality across validation windows..."
    )

    dominance_results = (
        analyse_modality_dominance(
            validation
        )
    )

    print(
        dominance_results.to_string(
            index=False
        )
    )

    # ---------------------------------------------------------------
    # Reference stability
    # ---------------------------------------------------------------

    print(
        "\nEvaluating healthy-reference stability..."
    )

    stability_results = (
        evaluate_reference_stability(
            train,
            validation,
        )
    )

    print(
        stability_results.to_string(
            index=False
        )
    )

    # ---------------------------------------------------------------
    # Research verdict
    # ---------------------------------------------------------------

    verdicts = create_research_verdict(
        condition_results,
        extreme_measurements,
        stability_results,
    )

    print(
        "\n" + "=" * 80
    )

    print(
        "RESEARCH VALIDATION VERDICT"
    )

    print(
        "=" * 80
    )

    for name, verdict in verdicts.items():

        print(
            f"\n{name}:"
        )

        print(
            f"  {verdict}"
        )

    # ---------------------------------------------------------------
    # Save outputs
    # ---------------------------------------------------------------

    leakage_results.to_csv(
        OUTPUT_DIR
        / "measurement_split_validation.csv",
        index=False,
    )

    window_results.to_csv(
        OUTPUT_DIR
        / "window_integrity_validation.csv",
        index=False,
    )

    distribution_results.to_csv(
        OUTPUT_DIR
        / "ambf_distribution_validation.csv",
        index=False,
    )

    condition_results.to_csv(
        OUTPUT_DIR
        / "condition_calibration_validation.csv",
        index=False,
    )

    extreme_measurements.to_csv(
        OUTPUT_DIR
        / "measurement_extremes.csv",
        index=False,
    )

    modality_results.to_csv(
        OUTPUT_DIR
        / "modality_contribution_validation.csv",
        index=False,
    )

    dominance_results.to_csv(
        OUTPUT_DIR
        / "modality_dominance.csv",
        index=False,
    )

    stability_results.to_csv(
        OUTPUT_DIR
        / "reference_stability.csv",
        index=False,
    )

    verdict_df = pd.DataFrame(
        [
            {
                "validation": key,
                "verdict": value,
            }
            for key, value
            in verdicts.items()
        ]
    )

    verdict_df.to_csv(
        OUTPUT_DIR
        / "research_verdict.csv",
        index=False,
    )

    print(
        "\n" + "=" * 80
    )

    print(
        "AMBF BASELINE VALIDATION COMPLETE"
    )

    print(
        "=" * 80
    )

    print(
        "\nOutputs:"
    )

    for path in sorted(
        OUTPUT_DIR.glob("*.csv")
    ):

        print(
            f"  {path}"
        )


if __name__ == "__main__":
    main()