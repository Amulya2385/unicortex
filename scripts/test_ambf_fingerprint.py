from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.ambf.fingerprint import (
    FINGERPRINT_VERSION,
    generate_fingerprint,
)
from src.ambf.representation import (
    ModalityRepresentationConfig,
    fit_ambf_representation,
)


DATASET_PATH = Path(
    "data/processed/behavioural_features/"
    "k001_behavioural_features.parquet"
)

REPRESENTATION_VERSION = (
    "ambf-representation-v1"
)


def main() -> None:
    print("=" * 78)
    print(
        "UNICORTEX AMBF BEHAVIOURAL FINGERPRINT TEST"
    )
    print("=" * 78)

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

    # ---------------------------------------------------------
    # Measurement-level split
    # ---------------------------------------------------------

    measurement_keys = (
        dataframe[
            [
                "source_file",
                "measurement_id",
            ]
        ]
        .drop_duplicates()
        .sort_values(
            [
                "source_file",
                "measurement_id",
            ]
        )
        .reset_index(drop=True)
    )

    training_measurements = (
        measurement_keys.iloc[:60]
    )

    validation_measurements = (
        measurement_keys.iloc[60:]
    )

    training_keys = set(
        zip(
            training_measurements[
                "source_file"
            ],
            training_measurements[
                "measurement_id"
            ],
        )
    )

    validation_keys = set(
        zip(
            validation_measurements[
                "source_file"
            ],
            validation_measurements[
                "measurement_id"
            ],
        )
    )

    training_mask = [
        (
            row.source_file,
            row.measurement_id,
        )
        in training_keys
        for row in dataframe.itertuples()
    ]

    validation_mask = [
        (
            row.source_file,
            row.measurement_id,
        )
        in validation_keys
        for row in dataframe.itertuples()
    ]

    training = dataframe.loc[
        training_mask
    ].reset_index(drop=True)

    validation = dataframe.loc[
        validation_mask
    ].reset_index(drop=True)

    print()
    print("Measurement-level split:")
    print(
        f"  Training measurements: "
        f"{len(training_measurements)}"
    )
    print(
        f"  Validation measurements: "
        f"{len(validation_measurements)}"
    )
    print(
        f"  Training rows: {len(training)}"
    )
    print(
        f"  Validation rows: {len(validation)}"
    )

    overlapping = (
        training_keys
        & validation_keys
    )

    if overlapping:
        raise AssertionError(
            "Training and validation measurements overlap."
        )

    # ---------------------------------------------------------
    # AMBF representation
    # ---------------------------------------------------------

    configs = [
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

    representation = (
        fit_ambf_representation(
            training,
            configs,
        )
    )

    print()
    print("AMBF representation:")
    print(
        f"  Dimensions: "
        f"{representation.dimensions}"
    )

    if representation.dimensions != 12:
        raise AssertionError(
            "Expected 12-dimensional AMBF "
            f"representation, got "
            f"{representation.dimensions}."
        )

    # ---------------------------------------------------------
    # Generate validation fingerprints
    # ---------------------------------------------------------

    fingerprints = generate_fingerprint(
        representation,
        validation,
        representation_version=(
            REPRESENTATION_VERSION
        ),
    )

    print()
    print("Fingerprint batch:")
    print(
        f"  Fingerprints: "
        f"{fingerprints.size}"
    )
    print(
        f"  Dimensions: "
        f"{fingerprints.dimensions}"
    )

    if fingerprints.size != len(
        validation
    ):
        raise AssertionError(
            "Fingerprint count does not match "
            "validation row count."
        )

    if fingerprints.dimensions != 12:
        raise AssertionError(
            "Fingerprint dimensionality is not 12."
        )

    # ---------------------------------------------------------
    # First fingerprint inspection
    # ---------------------------------------------------------

    first = fingerprints.fingerprints[0]

    print()
    print("First validation fingerprint:")
    print(
        f"  Machine: {first.machine_id}"
    )
    print(
        f"  Measurement: "
        f"{first.measurement_id}"
    )
    print(
        f"  Source file: "
        f"{first.source_file}"
    )
    print(
        f"  Operating condition: "
        f"{first.operating_condition}"
    )
    print(
        f"  Window ID: "
        f"{first.window_id}"
    )
    print(
        f"  Window index: "
        f"{first.window_index}"
    )
    print(
        f"  Window: "
        f"{first.window_start_time:.6f}s → "
        f"{first.window_end_time:.6f}s"
    )

    # ---------------------------------------------------------
    # Modality validation
    # ---------------------------------------------------------

    print()
    print("Modality dimensions:")

    expected_dimensions = {
        "mechanical": 4,
        "electrical": 3,
        "vibration": 5,
    }

    if (
        first.modality_dimensions
        != expected_dimensions
    ):
        raise AssertionError(
            "Unexpected modality dimensions: "
            f"{first.modality_dimensions}"
        )

    for modality, dimensions in (
        first.modality_dimensions.items()
    ):
        print(
            f"  {modality:<12} "
            f"{dimensions} dimensions"
        )

    # ---------------------------------------------------------
    # Fingerprint vector
    # ---------------------------------------------------------

    print()
    print("Fingerprint vector:")

    vector = first.vector()

    for index, value in enumerate(
        vector,
        start=1,
    ):
        print(
            f"  AMBF_{index:02d}"
            f"{' ' * 10}"
            f"{value:.9f}"
        )

    # ---------------------------------------------------------
    # Metadata validation
    # ---------------------------------------------------------

    print()
    print("Representation metadata:")
    print(
        f"  Representation version: "
        f"{first.representation_version}"
    )
    print(
        f"  Fingerprint version: "
        f"{first.fingerprint_version}"
    )

    if (
        first.representation_version
        != REPRESENTATION_VERSION
    ):
        raise AssertionError(
            "Unexpected representation version."
        )

    if (
        first.fingerprint_version
        != FINGERPRINT_VERSION
    ):
        raise AssertionError(
            "Unexpected fingerprint version."
        )

    # ---------------------------------------------------------
    # Provenance verification
    # ---------------------------------------------------------

    source_row = validation.iloc[0]

    if first.machine_id != str(
        source_row["machine_id"]
    ):
        raise AssertionError(
            "Machine provenance mismatch."
        )

    if first.measurement_id != int(
        source_row["measurement_id"]
    ):
        raise AssertionError(
            "Measurement provenance mismatch."
        )

    if first.source_file != str(
        source_row["source_file"]
    ):
        raise AssertionError(
            "Source-file provenance mismatch."
        )

    if (
        first.operating_condition
        != str(
            source_row[
                "operating_condition"
            ]
        )
    ):
        raise AssertionError(
            "Operating-condition provenance mismatch."
        )

    if first.window_id != str(
        source_row["window_id"]
    ):
        raise AssertionError(
            "Window provenance mismatch."
        )

    if first.window_index != int(
        source_row["window_index"]
    ):
        raise AssertionError(
            "Window-index provenance mismatch."
        )

    # ---------------------------------------------------------
    # Numerical integrity
    # ---------------------------------------------------------

    for fingerprint in (
        fingerprints.fingerprints
    ):
        if not np.all(
            np.isfinite(
                fingerprint.vector()
            )
        ):
            raise AssertionError(
                "Non-finite values detected "
                "in fingerprint."
            )

    # ---------------------------------------------------------
    # Serialization
    # ---------------------------------------------------------

    fingerprint_frame = (
        fingerprints.to_dataframe()
    )

    print()
    print("Serialized fingerprint dataset:")
    print(
        f"  Rows: {len(fingerprint_frame)}"
    )
    print(
        f"  Columns: "
        f"{len(fingerprint_frame.columns)}"
    )

    if len(fingerprint_frame) != len(
        validation
    ):
        raise AssertionError(
            "Serialized fingerprint row count "
            "does not match validation data."
        )

    ambf_columns = [
        column
        for column in fingerprint_frame.columns
        if column.startswith("ambf_")
    ]

    if len(ambf_columns) != 12:
        raise AssertionError(
            "Expected exactly 12 serialized "
            "AMBF dimensions."
        )

    # ---------------------------------------------------------
    # Final result
    # ---------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "AMBF BEHAVIOURAL FINGERPRINT TEST PASSED"
    )
    print("=" * 78)


if __name__ == "__main__":
    main()