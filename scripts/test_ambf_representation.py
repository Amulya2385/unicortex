from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.ambf.representation import (
    ModalityRepresentationConfig,
    fit_ambf_representation,
    representation_summary,
    transform_to_dataframe,
)


DATASET_PATH = Path(
    "data/processed/behavioural_features/"
    "k001_behavioural_features.parquet"
)


def main() -> None:
    print("=" * 78)
    print("UNICORTEX AMBF REPRESENTATION ENGINE TEST")
    print("=" * 78)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Behavioural dataset not found: {DATASET_PATH}"
        )

    dataframe = pd.read_parquet(DATASET_PATH)

    print()
    print("Input dataset:")
    print(f"  Rows: {len(dataframe)}")
    print(f"  Columns: {len(dataframe.columns)}")

    # ---------------------------------------------------------
    # Measurement-level reference split
    # ---------------------------------------------------------
    #
    # This is deliberately deterministic.
    # Sprint 2 will later move the split logic into a reusable
    # experiment component.
    #
    # For this Phase 2A test, use the first 60 unique
    # measurement IDs as fitting observations.
    # ---------------------------------------------------------

    measurement_keys = (
        dataframe[
            ["source_file", "measurement_id"]
        ]
        .drop_duplicates()
        .sort_values(
            ["source_file", "measurement_id"]
        )
    )

    if len(measurement_keys) < 2:
        raise ValueError(
            "Expected multiple measurements for "
            "measurement-level validation."
        )

    training_measurements = measurement_keys.iloc[
        : int(len(measurement_keys) * 0.75)
    ]

    training_index = dataframe.set_index(
        ["source_file", "measurement_id"]
    ).index.isin(
        training_measurements.set_index(
            ["source_file", "measurement_id"]
        ).index
    )

    training = dataframe.loc[
        training_index
    ].reset_index(drop=True)

    validation = dataframe.loc[
        ~training_index
    ].reset_index(drop=True)

    print()
    print("Measurement-level split:")
    print(f"  Training measurements: {len(training_measurements)}")
    print(
        f"  Validation measurements: "
        f"{validation[['source_file', 'measurement_id']].drop_duplicates().shape[0]}"
    )
    print(f"  Training rows: {len(training)}")
    print(f"  Validation rows: {len(validation)}")

    # ---------------------------------------------------------
    # Fit AMBF representation ONLY on training measurements
    # ---------------------------------------------------------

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

    representation = fit_ambf_representation(
        training,
        configs,
    )

    print()
    print("AMBF representation:")
    print(
        f"  Total dimensions: "
        f"{representation.dimensions}"
    )

    summary = representation_summary(
        representation
    )

    print()
    print("Modality representation:")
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

    # ---------------------------------------------------------
    # Transform unseen validation measurements
    # ---------------------------------------------------------

    validation_fingerprint = transform_to_dataframe(
        representation,
        validation,
    )

    print()
    print("Validation transformation:")
    print(
        f"  Rows transformed: "
        f"{len(validation_fingerprint)}"
    )
    print(
        f"  Fingerprint dimensions: "
        f"{validation_fingerprint.shape[1]}"
    )

    if len(validation_fingerprint) != len(validation):
        raise AssertionError(
            "Transformation changed the number of observations."
        )

    if validation_fingerprint.shape[1] != 12:
        raise AssertionError(
            "Expected 12 AMBF dimensions from the "
            "current Sprint-1 candidate representation."
        )

    if not validation_fingerprint.notna().all().all():
        raise AssertionError(
            "AMBF fingerprint contains missing values."
        )

    if not validation_fingerprint.apply(
        lambda column: column.map(
            lambda value: pd.notna(value)
            and value != float("inf")
            and value != float("-inf")
        ).all()
    ).all():
        raise AssertionError(
            "AMBF fingerprint contains non-finite values."
        )

    print()
    print("First validation fingerprint:")
    print(
        validation_fingerprint.iloc[
            0
        ].to_string()
    )

    print()
    print("=" * 78)
    print("AMBF REPRESENTATION ENGINE TEST PASSED")
    print("=" * 78)


if __name__ == "__main__":
    main()