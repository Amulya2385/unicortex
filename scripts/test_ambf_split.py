from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.ambf.split import (
    create_stratified_measurement_split,
)


DATASET_PATH = Path(
    "data/processed/behavioural_features/"
    "k001_behavioural_features.parquet"
)


def main() -> None:
    print("=" * 78)
    print(
        "UNICORTEX AMBF STRATIFIED MEASUREMENT SPLIT TEST"
    )
    print("=" * 78)

    dataframe = pd.read_parquet(
        DATASET_PATH
    )

    split = (
        create_stratified_measurement_split(
            dataframe,
            validation_measurements_per_condition=5,
        )
    )

    overlap = (
        split.overlapping_measurements()
    )

    print()
    print("Training measurements by condition:")
    print(
        split.training_measurements[
            "operating_condition"
        ]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print()
    print("Validation measurements by condition:")
    print(
        split.validation_measurements[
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
        f"{len(split.training_measurements)}"
    )
    print(
        f"  Validation measurements: "
        f"{len(split.validation_measurements)}"
    )
    print(
        f"  Training windows: "
        f"{len(split.training)}"
    )
    print(
        f"  Validation windows: "
        f"{len(split.validation)}"
    )
    print(
        f"  Overlapping measurements: "
        f"{len(overlap)}"
    )

    if overlap:
        raise AssertionError(
            "Measurement overlap detected."
        )

    expected_conditions = {
        "N09_M07_F10",
        "N15_M01_F10",
        "N15_M07_F04",
        "N15_M07_F10",
    }

    train_conditions = set(
        split.training_measurements[
            "operating_condition"
        ]
    )

    validation_conditions = set(
        split.validation_measurements[
            "operating_condition"
        ]
    )

    if train_conditions != expected_conditions:
        raise AssertionError(
            "Training condition coverage is incorrect."
        )

    if validation_conditions != expected_conditions:
        raise AssertionError(
            "Validation condition coverage is incorrect."
        )

    print()
    print("=" * 78)
    print(
        "AMBF STRATIFIED MEASUREMENT SPLIT TEST PASSED"
    )
    print("=" * 78)


if __name__ == "__main__":
    main()