from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.data.paderborn_loader import (
    load_paderborn_measurement,
)

from src.preprocessing.context import (
    align_temperature_to_windows,
)

from src.preprocessing.features import (
    build_behavioural_feature_vector,
)

from src.preprocessing.windowing import (
    WindowConfig,
    create_measurement_windows,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "K001"
    / "K001"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "behavioural_features"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT_PARQUET = (
    OUTPUT_DIR
    / "k001_behavioural_features.parquet"
)

OUTPUT_CSV = (
    OUTPUT_DIR
    / "k001_behavioural_features.csv"
)


WINDOW_CONFIG = WindowConfig(
    window_seconds=1.0,
    step_seconds=0.5,
)


def extract_filename_metadata(
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """
    Extract stable measurement metadata for dataset rows.
    """

    return {
        "machine_id": metadata[
            "machine_id"
        ],
        "measurement_id": metadata[
            "measurement_id"
        ],
        "file_measurement_index": metadata[
            "measurement_id"
        ],
        "speed_code": metadata[
            "speed_code"
        ],
        "torque_code": metadata[
            "torque_code"
        ],
        "force_code": metadata[
            "force_code"
        ],
        "operating_condition": metadata[
            "operating_condition"
        ],
        "revision_major": metadata[
            "revision_major"
        ],
        "revision_minor": metadata[
            "revision_minor"
        ],
    }


def build_measurement_rows(
    mat_path: Path,
) -> list[dict[str, Any]]:
    """
    Convert one Paderborn measurement into behavioural
    feature rows.
    """

    measurement = load_paderborn_measurement(
        mat_path
    )

    metadata = measurement[
        "metadata"
    ]

    windowed_signals = (
        create_measurement_windows(
            measurement=measurement,
            config=WINDOW_CONFIG,
        )
    )

    if not windowed_signals:
        return []

    # ---------------------------------------------------------
    # Determine how many common behavioural windows exist.
    # ---------------------------------------------------------

    window_counts = [
        len(windows)
        for windows in windowed_signals.values()
    ]

    number_of_windows = min(
        window_counts
    )

    if number_of_windows == 0:
        return []

    # ---------------------------------------------------------
    # Temperature context
    # ---------------------------------------------------------

    temperature_signal = (
        measurement["signals"].get(
            "temp_2_bearing_module"
        )
    )

    temperature_alignment = []

    if temperature_signal is not None:

        reference_windows = (
            windowed_signals[
                "vibration_1"
            ]
        )

        temperature_alignment = (
            align_temperature_to_windows(
                windows=reference_windows,
                temperature_signal=temperature_signal,
            )
        )

    # ---------------------------------------------------------
    # Build rows
    # ---------------------------------------------------------

    rows: list[dict[str, Any]] = []

    base_metadata = (
        extract_filename_metadata(
            metadata
        )
    )

    source_file = mat_path.name

    for window_index in range(
        number_of_windows
    ):

        feature_vector = (
            build_behavioural_feature_vector(
                windowed_signals=windowed_signals,
                window_index=window_index,
            )
        )

        reference_window = (
            windowed_signals[
                "vibration_1"
            ][window_index]
        )

        row: dict[str, Any] = {
            **base_metadata,

            "source_file": source_file,

            "window_index": window_index,

            "window_id": (
                f"{metadata['machine_id']}_"
                f"M{metadata['measurement_id']:03d}_"
                f"W{window_index:03d}"
            ),

            "window_start_time": (
                reference_window.start_time
            ),

            "window_end_time": (
                reference_window.end_time
            ),

            "window_center_time": (
                (
                    reference_window.start_time
                    + reference_window.end_time
                )
                / 2.0
            ),
        }

        # -----------------------------------------------------
        # Add 32 behavioural features.
        # -----------------------------------------------------

        row.update(
            feature_vector
        )

        # -----------------------------------------------------
        # Add thermal context.
        # -----------------------------------------------------

        if (
            temperature_alignment
            and window_index
            < len(temperature_alignment)
        ):

            thermal = (
                temperature_alignment[
                    window_index
                ]
            )

            row[
                "temperature"
            ] = thermal[
                "context_value"
            ]

            row[
                "temperature_timestamp"
            ] = thermal[
                "context_timestamp"
            ]

            row[
                "temperature_source_index"
            ] = thermal[
                "context_source_index"
            ]

            row[
                "temperature_time_offset_seconds"
            ] = thermal[
                "context_time_offset_seconds"
            ]

        else:

            row[
                "temperature"
            ] = float("nan")

            row[
                "temperature_timestamp"
            ] = float("nan")

            row[
                "temperature_source_index"
            ] = -1

            row[
                "temperature_time_offset_seconds"
            ] = float("nan")

        rows.append(row)

    return rows


def main() -> None:

    print("=" * 80)
    print(
        "UNICORTEX BEHAVIOURAL DATASET BUILDER"
    )
    print("=" * 80)

    mat_files = sorted(
        RAW_ROOT.glob("*.mat")
    )

    print(
        f"\nMAT files found: "
        f"{len(mat_files)}"
    )

    if not mat_files:
        raise FileNotFoundError(
            f"No MAT files found in {RAW_ROOT}"
        )

    all_rows: list[dict[str, Any]] = []

    for index, mat_path in enumerate(
        mat_files,
        start=1,
    ):

        print(
            f"[{index}/{len(mat_files)}] "
            f"Processing {mat_path.name}"
        )

        rows = build_measurement_rows(
            mat_path
        )

        all_rows.extend(rows)

    # ---------------------------------------------------------
    # Build dataframe
    # ---------------------------------------------------------

    dataframe = pd.DataFrame(
        all_rows
    )

    if dataframe.empty:
        raise RuntimeError(
            "No behavioural rows were generated."
        )

    # Stable column ordering.
    metadata_columns = [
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
    ]

    thermal_columns = [
        "temperature",
        "temperature_timestamp",
        "temperature_source_index",
        "temperature_time_offset_seconds",
    ]

    feature_columns = sorted(
        [
            column
            for column in dataframe.columns
            if column not in metadata_columns
            and column not in thermal_columns
        ]
    )

    dataframe = dataframe[
        metadata_columns
        + feature_columns
        + thermal_columns
    ]

    # ---------------------------------------------------------
    # Save
    # ---------------------------------------------------------

    dataframe.to_parquet(
        OUTPUT_PARQUET,
        index=False,
    )

    dataframe.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    # ---------------------------------------------------------
    # Summary
    # ---------------------------------------------------------

    print("\n" + "=" * 80)
    print(
        "BEHAVIOURAL DATASET CREATED"
    )
    print("=" * 80)

    print(
        f"Rows: {len(dataframe)}"
    )

    print(
        f"Columns: {len(dataframe.columns)}"
    )

    print(
        f"Output Parquet: "
        f"{OUTPUT_PARQUET}"
    )

    print(
        f"Output CSV: "
        f"{OUTPUT_CSV}"
    )

    print("\nRows by operating condition:")

    print(
        dataframe[
            "operating_condition"
        ].value_counts().sort_index()
    )

    print(
        "\nWindows per measurement:"
    )

    print(
        dataframe.groupby(
            [
                "machine_id",
                "measurement_id",
            ]
        ).size().describe()
    )


if __name__ == "__main__":
    main()