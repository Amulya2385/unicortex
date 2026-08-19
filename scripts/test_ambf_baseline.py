from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.ambf.baseline import (
    MODALITIES,
    calculate_modality_distance,
    fit_context_conditioned_baseline,
)
from src.ambf.representation import (
    ModalityRepresentationConfig,
    fit_ambf_representation,
    transform_to_dataframe,
)


DATASET_PATH = Path(
    "data/processed/behavioural_features/"
    "k001_behavioural_features.parquet"
)

MACHINE_ID = "K001"

TRAINING_FRACTION = 0.75


def build_measurement_split(
    dataframe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Create a deterministic, stratified measurement-level split.

    Every operating condition is represented in both populations.

    Current K001 design:
        20 measurements / condition
        15 training measurements / condition
         5 validation measurements / condition

    Splitting occurs at measurement level, never at individual
    behavioural-window level.
    """

    required_columns = {
        "source_file",
        "measurement_id",
        "operating_condition",
    }

    missing = required_columns.difference(
        dataframe.columns
    )

    if missing:
        raise ValueError(
            "Dataset is missing required measurement columns: "
            f"{sorted(missing)}"
        )

    measurement_keys = (
        dataframe[
            [
                "source_file",
                "measurement_id",
                "operating_condition",
            ]
        ]
        .drop_duplicates()
        .sort_values(
            [
                "operating_condition",
                "source_file",
                "measurement_id",
            ]
        )
        .reset_index(drop=True)
    )

    if measurement_keys.empty:
        raise ValueError(
            "No measurements found in behavioural dataset."
        )

    training_parts: list[pd.DataFrame] = []
    validation_parts: list[pd.DataFrame] = []

    for operating_condition, condition_measurements in (
        measurement_keys.groupby(
            "operating_condition",
            sort=True,
        )
    ):
        condition_measurements = (
            condition_measurements.reset_index(drop=True)
        )

        measurement_count = len(
            condition_measurements
        )

        if measurement_count < 2:
            raise ValueError(
                f"Operating condition "
                f"{operating_condition!r} has only "
                f"{measurement_count} measurement(s). "
                "At least two are required."
            )

        training_count = int(
            measurement_count * TRAINING_FRACTION
        )

        # Always preserve at least one validation measurement.
        training_count = min(
            max(training_count, 1),
            measurement_count - 1,
        )

        training_parts.append(
            condition_measurements.iloc[
                :training_count
            ]
        )

        validation_parts.append(
            condition_measurements.iloc[
                training_count:
            ]
        )

    training_measurements = pd.concat(
        training_parts,
        ignore_index=True,
    )

    validation_measurements = pd.concat(
        validation_parts,
        ignore_index=True,
    )

    training_keys = set(
        zip(
            training_measurements["source_file"],
            training_measurements["measurement_id"],
        )
    )

    validation_keys = set(
        zip(
            validation_measurements["source_file"],
            validation_measurements["measurement_id"],
        )
    )

    overlap = training_keys.intersection(
        validation_keys
    )

    if overlap:
        raise AssertionError(
            "Measurement leakage detected between "
            f"training and validation: {sorted(overlap)}"
        )

    def measurement_key(row: object) -> tuple:
        return (
            getattr(row, "source_file"),
            getattr(row, "measurement_id"),
        )

    training_mask = dataframe.apply(
        lambda row: (
            row["source_file"],
            row["measurement_id"],
        ) in training_keys,
        axis=1,
    )

    validation_mask = dataframe.apply(
        lambda row: (
            row["source_file"],
            row["measurement_id"],
        ) in validation_keys,
        axis=1,
    )

    training = dataframe.loc[
        training_mask
    ].reset_index(drop=True)

    validation = dataframe.loc[
        validation_mask
    ].reset_index(drop=True)

    if len(training) == 0:
        raise AssertionError(
            "Training split contains no behavioural windows."
        )

    if len(validation) == 0:
        raise AssertionError(
            "Validation split contains no behavioural windows."
        )

    return training, validation


def build_ambf_representation(
    training: pd.DataFrame,
):
    """
    Fit the Sprint-1 validated AMBF candidate representation.

    Current representation:
        mechanical: 12 -> 4
        electrical: 8 -> 3
        vibration: 12 -> 5

    Total:
        32 -> 12
    """

    configs = [
        ModalityRepresentationConfig(
            modality="mechanical",
            n_components=4,
        ),
        ModalityRepresentationConfig(
            modality="electrical",
            n_components=3,
        ),
        ModalityRepresentationConfig(
            modality="vibration",
            n_components=5,
        ),
    ]

    return fit_ambf_representation(
        training,
        configs,
    )


def attach_metadata(
    source: pd.DataFrame,
    ambf: pd.DataFrame,
) -> pd.DataFrame:
    """
    Attach machine and operating-condition metadata to AMBF vectors.
    """

    metadata = source[
        [
            "machine_id",
            "operating_condition",
        ]
    ].reset_index(drop=True)

    return pd.concat(
        [
            metadata,
            ambf.reset_index(drop=True),
        ],
        axis=1,
    )


def calculate_validation_distances(
    validation_ambf: pd.DataFrame,
    baseline,
) -> pd.DataFrame:
    """
    Calculate continuous modality-level behavioural distances.

    These are deviation primitives for Sprint 3.

    No anomaly threshold or state classification is applied here.
    """

    distance_records: list[dict[str, object]] = []

    for operating_condition, condition_frame in (
        validation_ambf.groupby(
            "operating_condition",
            sort=True,
        )
    ):
        condition_baselines = baseline.get_condition(
            str(operating_condition)
        )

        for modality in MODALITIES:
            prefix = f"ambf_{modality}_"

            columns = sorted(
                [
                    column
                    for column in condition_frame.columns
                    if column.startswith(prefix)
                ],
                key=lambda column: int(
                    column.rsplit("_", 1)[-1]
                ),
            )

            if not columns:
                raise AssertionError(
                    f"No AMBF columns found for "
                    f"modality {modality!r}."
                )

            values = condition_frame[
                columns
            ].to_numpy(dtype=float)

            distances = calculate_modality_distance(
                values,
                condition_baselines[modality],
            )

            for distance in distances:
                distance_records.append(
                    {
                        "operating_condition": str(
                            operating_condition
                        ),
                        "modality": modality,
                        "distance": float(distance),
                    }
                )

    result = pd.DataFrame(
        distance_records
    )

    if result.empty:
        raise AssertionError(
            "No validation modality distances were generated."
        )

    if not result["distance"].map(
        lambda value: (
            pd.notna(value)
            and value >= 0
            and value != float("inf")
            and value != float("-inf")
        )
    ).all():
        raise AssertionError(
            "Invalid baseline distances detected."
        )

    return result


def main() -> None:
    print("=" * 78)
    print("UNICORTEX AMBF MACHINE-SPECIFIC BASELINE TEST")
    print("=" * 78)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Behavioural dataset not found: "
            f"{DATASET_PATH}"
        )

    dataframe = pd.read_parquet(
        DATASET_PATH
    )

    print()
    print("Input dataset:")
    print(f"  Rows: {len(dataframe)}")
    print(f"  Columns: {len(dataframe.columns)}")

    # ---------------------------------------------------------
    # Measurement-level stratified split
    # ---------------------------------------------------------

    training, validation = build_measurement_split(
        dataframe
    )

    training_measurements = (
        training[
            [
                "source_file",
                "measurement_id",
                "operating_condition",
            ]
        ]
        .drop_duplicates()
    )

    validation_measurements = (
        validation[
            [
                "source_file",
                "measurement_id",
                "operating_condition",
            ]
        ]
        .drop_duplicates()
    )

    print()
    print("Stratified measurement-level split:")

    print()
    print("Training measurements by condition:")
    print(
        training_measurements[
            "operating_condition"
        ]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print()
    print("Validation measurements by condition:")
    print(
        validation_measurements[
            "operating_condition"
        ]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print()
    print("Split totals:")
    print(
        f"  Training measurements: "
        f"{len(training_measurements)}"
    )
    print(
        f"  Validation measurements: "
        f"{len(validation_measurements)}"
    )
    print(
        f"  Training windows: "
        f"{len(training)}"
    )
    print(
        f"  Validation windows: "
        f"{len(validation)}"
    )

    # ---------------------------------------------------------
    # Explicit leakage verification
    # ---------------------------------------------------------

    training_keys = set(
        zip(
            training_measurements["source_file"],
            training_measurements["measurement_id"],
        )
    )

    validation_keys = set(
        zip(
            validation_measurements["source_file"],
            validation_measurements["measurement_id"],
        )
    )

    overlap = training_keys.intersection(
        validation_keys
    )

    print()
    print("Measurement separation:")
    print(f"  Overlapping measurements: {len(overlap)}")

    if overlap:
        raise AssertionError(
            "Training/validation measurement leakage detected."
        )

    # ---------------------------------------------------------
    # Verify operating-condition coverage
    # ---------------------------------------------------------

    training_conditions = set(
        training_measurements[
            "operating_condition"
        ].astype(str)
    )

    validation_conditions = set(
        validation_measurements[
            "operating_condition"
        ].astype(str)
    )

    print()
    print("Operating-condition coverage:")
    print(
        f"  Training conditions: "
        f"{len(training_conditions)}"
    )
    print(
        f"  Validation conditions: "
        f"{len(validation_conditions)}"
    )

    if training_conditions != validation_conditions:
        raise AssertionError(
            "Training and validation do not contain "
            "the same operating-condition set."
        )

    # ---------------------------------------------------------
    # Fit AMBF representation ONLY on training measurements
    # ---------------------------------------------------------

    representation = build_ambf_representation(
        training
    )

    print()
    print("AMBF representation:")
    print(
        f"  Dimensions: "
        f"{representation.dimensions}"
    )

    if representation.dimensions != 12:
        raise AssertionError(
            "Expected the current Sprint-1 validated "
            "candidate representation to produce "
            "12 AMBF dimensions."
        )

    # ---------------------------------------------------------
    # Transform training and validation data
    # ---------------------------------------------------------

    training_vectors = transform_to_dataframe(
        representation,
        training,
    )

    validation_vectors = transform_to_dataframe(
        representation,
        validation,
    )

    training_ambf = attach_metadata(
        training,
        training_vectors,
    )

    validation_ambf = attach_metadata(
        validation,
        validation_vectors,
    )

    print()
    print("AMBF transformation:")
    print(
        f"  Training vectors: "
        f"{len(training_ambf)}"
    )
    print(
        f"  Validation vectors: "
        f"{len(validation_ambf)}"
    )
    print(
        f"  Dimensions: "
        f"{validation_vectors.shape[1]}"
    )

    # ---------------------------------------------------------
    # Fit machine-specific context-conditioned baseline
    # ---------------------------------------------------------

    baseline = fit_context_conditioned_baseline(
        training_ambf,
        machine_id=MACHINE_ID,
    )

    print()
    print("Machine:")
    print(f"  {baseline.machine_id}")

    print()
    print("Baseline version:")
    print(f"  {baseline.baseline_version}")

    print()
    print("Operating conditions:")
    for condition in baseline.conditions():
        print(f"  {condition}")

    # ---------------------------------------------------------
    # Verify baseline coverage
    # ---------------------------------------------------------

    baseline_conditions = set(
        baseline.conditions()
    )

    if baseline_conditions != validation_conditions:
        raise AssertionError(
            "Baseline operating-condition coverage does not "
            "match validation operating-condition coverage."
        )

    print()
    print("Baseline statistics:")

    summary = baseline.summary()

    print(
        summary[
            [
                "operating_condition",
                "modality",
                "n_observations",
                "dimensions",
            ]
        ].to_string(index=False)
    )

    # ---------------------------------------------------------
    # Expected K001 structure
    # ---------------------------------------------------------

    expected_modalities = set(
        MODALITIES
    )

    for condition in baseline.conditions():
        actual_modalities = set(
            baseline.baselines[
                condition
            ].keys()
        )

        if actual_modalities != expected_modalities:
            raise AssertionError(
                f"Baseline for {condition!r} does not "
                "contain all required AMBF modalities."
            )

    # ---------------------------------------------------------
    # Continuous validation distances
    # ---------------------------------------------------------

    distance_frame = calculate_validation_distances(
        validation_ambf,
        baseline,
    )

    print()
    print("Validation modality-distance summary:")

    print(
        distance_frame.groupby(
            [
                "operating_condition",
                "modality",
            ]
        )["distance"]
        .agg(
            [
                "count",
                "mean",
                "median",
                "max",
            ]
        )
        .to_string()
    )

    # ---------------------------------------------------------
    # Distance integrity
    # ---------------------------------------------------------

    expected_distance_rows = (
        len(validation)
        * len(MODALITIES)
    )

    if len(distance_frame) != expected_distance_rows:
        raise AssertionError(
            "Unexpected number of validation distance "
            f"records: {len(distance_frame)}; "
            f"expected {expected_distance_rows}."
        )

    if not distance_frame["distance"].map(
        lambda value: (
            pd.notna(value)
            and value >= 0
            and value != float("inf")
            and value != float("-inf")
        )
    ).all():
        raise AssertionError(
            "Validation distance integrity check failed."
        )

    # ---------------------------------------------------------
    # Final result
    # ---------------------------------------------------------

    print()
    print("=" * 78)
    print("AMBF MACHINE-SPECIFIC BASELINE TEST PASSED")
    print("=" * 78)


if __name__ == "__main__":
    main()