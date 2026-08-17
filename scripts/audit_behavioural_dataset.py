from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "behavioural_features"
    / "k001_behavioural_features.parquet"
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


def main() -> None:

    print("=" * 80)
    print(
        "UNICORTEX BEHAVIOURAL DATASET AUDIT"
    )
    print("=" * 80)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    dataframe = pd.read_parquet(
        DATASET_PATH
    )

    print(
        f"\nDataset shape: "
        f"{dataframe.shape}"
    )

    # ---------------------------------------------------------
    # Required columns
    # ---------------------------------------------------------

    required_columns = {
        "machine_id",
        "measurement_id",
        "operating_condition",
        "window_id",
        "window_index",
        "window_start_time",
        "window_end_time",
        "window_center_time",
        "temperature",
    }

    missing_columns = (
        required_columns
        - set(dataframe.columns)
    )

    print(
        f"\nMissing required columns: "
        f"{len(missing_columns)}"
    )

    if missing_columns:
        print(
            sorted(missing_columns)
        )
        raise AssertionError(
            "Required columns are missing."
        )

    # ---------------------------------------------------------
    # Duplicate windows
    # ---------------------------------------------------------

    duplicate_count = int(
        dataframe[
            "window_id"
        ].duplicated().sum()
    )

    print(
        f"Duplicate window IDs: "
        f"{duplicate_count}"
    )

    assert duplicate_count == 0

    # ---------------------------------------------------------
    # Missing values
    # ---------------------------------------------------------

    missing_counts = (
        dataframe.isna().sum()
    )

    feature_columns = [
        column
        for column in dataframe.columns
        if column not in IDENTITY_COLUMNS
    ]

    feature_missing = int(
        dataframe[
            feature_columns
        ].isna().sum().sum()
    )

    print(
        f"Missing feature values: "
        f"{feature_missing}"
    )

    assert feature_missing == 0

    # ---------------------------------------------------------
    # Non-finite numerical values
    # ---------------------------------------------------------

    numerical_columns = (
        dataframe.select_dtypes(
            include=np.number
        ).columns
    )

    nonfinite_count = 0

    for column in numerical_columns:

        values = dataframe[
            column
        ].to_numpy(dtype=float)

        nonfinite_count += int(
            (~np.isfinite(values)).sum()
        )

    print(
        f"Non-finite numerical values: "
        f"{nonfinite_count}"
    )

    assert nonfinite_count == 0

    # ---------------------------------------------------------
    # Window duration
    # ---------------------------------------------------------

    durations = (
        dataframe[
            "window_end_time"
        ]
        - dataframe[
            "window_start_time"
        ]
    )

    duration_error = np.abs(
        durations - 1.0
    )

    print(
        f"Maximum window-duration error: "
        f"{duration_error.max():.12f} s"
    )

    assert (
        duration_error.max()
        < 1e-9
    )

    # ---------------------------------------------------------
    # Window ordering
    # ---------------------------------------------------------

    invalid_order = (
        dataframe[
            "window_end_time"
        ]
        <= dataframe[
            "window_start_time"
        ]
    ).sum()

    print(
        f"Invalid window boundaries: "
        f"{invalid_order}"
    )

    assert invalid_order == 0

    # ---------------------------------------------------------
    # Operating conditions
    # ---------------------------------------------------------

    print(
        "\nRows by operating condition:"
    )

    print(
        dataframe[
            "operating_condition"
        ].value_counts().sort_index()
    )

    # ---------------------------------------------------------
    # Measurements per operating condition
    # ---------------------------------------------------------

    measurement_counts = (
        dataframe.groupby(
            "operating_condition"
        )[
            "measurement_id"
        ]
        .nunique()
        .sort_index()
    )

    print(
        "\nMeasurements by operating condition:"
    )

    print(
        measurement_counts
    )

    # ---------------------------------------------------------
    # Windows per measurement
    # ---------------------------------------------------------

    windows_per_measurement = (
        dataframe.groupby(
            [
                "machine_id",
                "measurement_id",
            ]
        )
        .size()
    )

    print(
        "\nWindows per measurement:"
    )

    print(
        windows_per_measurement.describe()
    )

    assert (
        windows_per_measurement.min()
        >= 1
    )

    # ---------------------------------------------------------
    # Thermal alignment
    # ---------------------------------------------------------

    thermal_offsets = dataframe[
        "temperature_time_offset_seconds"
    ]

    print(
        "\nThermal alignment:"
    )

    print(
        thermal_offsets.describe()
    )

    # ---------------------------------------------------------
    # Feature count
    # ---------------------------------------------------------

    feature_count = len(
        [
            column
            for column in dataframe.columns
            if column not in IDENTITY_COLUMNS
        ]
    )

    print(
        f"\nBehavioural feature count: "
        f"{feature_count}"
    )

    assert feature_count == 32

    # ---------------------------------------------------------
    # Final verdict
    # ---------------------------------------------------------

    print("\n" + "=" * 80)
    print(
        "DATASET AUDIT PASSED"
    )
    print("=" * 80)


if __name__ == "__main__":
    main()