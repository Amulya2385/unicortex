from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class MeasurementSplit:
    """
    Canonical UniCortex measurement-level split.

    The split is stratified by operating condition so that
    every condition represented in the source dataset is
    represented in both training and validation populations.

    Individual windows from one measurement are never divided
    between training and validation.
    """

    training: pd.DataFrame
    validation: pd.DataFrame

    training_measurements: pd.DataFrame
    validation_measurements: pd.DataFrame

    def overlapping_measurements(self) -> set[tuple[str, int]]:
        train_keys = set(
            zip(
                self.training_measurements[
                    "source_file"
                ],
                self.training_measurements[
                    "measurement_id"
                ],
            )
        )

        validation_keys = set(
            zip(
                self.validation_measurements[
                    "source_file"
                ],
                self.validation_measurements[
                    "measurement_id"
                ],
            )
        )

        return train_keys & validation_keys


def create_stratified_measurement_split(
    dataframe: pd.DataFrame,
    *,
    validation_measurements_per_condition: int = 5,
) -> MeasurementSplit:
    """
    Create the canonical UniCortex measurement-level split.

    For the current Sprint 2 dataset:

        4 operating conditions
        20 measurements / condition
        15 train / 5 validation

    The function does not assume that globally sorted
    measurements correspond to operating-condition strata.

    Selection is performed independently inside each
    operating condition.
    """

    required_columns = {
        "source_file",
        "measurement_id",
        "operating_condition",
    }

    missing = sorted(
        required_columns
        - set(dataframe.columns)
    )

    if missing:
        raise ValueError(
            "Missing required columns: "
            f"{missing}"
        )

    if dataframe.empty:
        raise ValueError(
            "Cannot split an empty dataframe."
        )

    if (
        validation_measurements_per_condition
        <= 0
    ):
        raise ValueError(
            "validation_measurements_per_condition "
            "must be greater than zero."
        )

    measurement_table = (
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

    duplicate_measurements = (
        measurement_table[
            [
                "source_file",
                "measurement_id",
            ]
        ]
        .duplicated()
        .any()
    )

    if duplicate_measurements:
        raise ValueError(
            "A source_file / measurement_id pair "
            "maps to multiple operating conditions."
        )

    train_records = []
    validation_records = []

    for condition, condition_measurements in (
        measurement_table.groupby(
            "operating_condition",
            sort=True,
        )
    ):
        condition_measurements = (
            condition_measurements
            .sort_values(
                [
                    "source_file",
                    "measurement_id",
                ]
            )
            .reset_index(drop=True)
        )

        total = len(
            condition_measurements
        )

        if total <= (
            validation_measurements_per_condition
        ):
            raise ValueError(
                f"Operating condition "
                f"{condition!r} contains only "
                f"{total} measurements. "
                f"At least "
                f"{validation_measurements_per_condition + 1} "
                "are required."
            )

        validation_part = (
            condition_measurements.tail(
                validation_measurements_per_condition
            )
        )

        training_part = (
            condition_measurements.iloc[
                : total
                - validation_measurements_per_condition
            ]
        )

        train_records.append(
            training_part
        )

        validation_records.append(
            validation_part
        )

    training_measurements = (
        pd.concat(
            train_records,
            ignore_index=True,
        )
        .sort_values(
            [
                "operating_condition",
                "source_file",
                "measurement_id",
            ]
        )
        .reset_index(drop=True)
    )

    validation_measurements = (
        pd.concat(
            validation_records,
            ignore_index=True,
        )
        .sort_values(
            [
                "operating_condition",
                "source_file",
                "measurement_id",
            ]
        )
        .reset_index(drop=True)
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

    overlap = (
        training_keys
        & validation_keys
    )

    if overlap:
        raise AssertionError(
            "Measurement-level leakage detected: "
            f"{sorted(overlap)}"
        )

    def row_key(row) -> tuple[str, int]:
        return (
            row.source_file,
            row.measurement_id,
        )

    training_mask = [
        row_key(row) in training_keys
        for row in dataframe.itertuples()
    ]

    validation_mask = [
        row_key(row) in validation_keys
        for row in dataframe.itertuples()
    ]

    training = (
        dataframe.loc[
            training_mask
        ]
        .reset_index(drop=True)
    )

    validation = (
        dataframe.loc[
            validation_mask
        ]
        .reset_index(drop=True)
    )

    # Every source measurement must belong to exactly one split.
    source_keys = set(
        zip(
            measurement_table[
                "source_file"
            ],
            measurement_table[
                "measurement_id"
            ],
        )
    )

    if (
        training_keys
        | validation_keys
    ) != source_keys:
        raise AssertionError(
            "Some measurements were lost during "
            "split construction."
        )

    if (
        training_keys
        & validation_keys
    ):
        raise AssertionError(
            "Training and validation measurements overlap."
        )

    return MeasurementSplit(
        training=training,
        validation=validation,
        training_measurements=(
            training_measurements
        ),
        validation_measurements=(
            validation_measurements
        ),
    )