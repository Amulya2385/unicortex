from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.ambf.adaptation import (
    AdaptationPolicy,
    BaselineAdapter,
)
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


def main() -> None:
    print("=" * 78)
    print("UNICORTEX AMBF BASELINE ADAPTATION TEST")
    print("=" * 78)

    dataframe = pd.read_parquet(
        DATASET_PATH
    )

    # ---------------------------------------------------------
    # Deterministic measurement-level stratified split
    # ---------------------------------------------------------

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

    training_parts = []
    validation_parts = []

    for _, group in measurement_keys.groupby(
        "operating_condition",
        sort=True,
    ):
        split_index = int(
            len(group) * 0.75
        )

        training_parts.append(
            group.iloc[:split_index]
        )

        validation_parts.append(
            group.iloc[split_index:]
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

    training = dataframe[
        dataframe.apply(
            lambda row: (
                row["source_file"],
                row["measurement_id"],
            ) in training_keys,
            axis=1,
        )
    ].reset_index(drop=True)

    validation = dataframe[
        dataframe.apply(
            lambda row: (
                row["source_file"],
                row["measurement_id"],
            ) in validation_keys,
            axis=1,
        )
    ].reset_index(drop=True)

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

    representation = fit_ambf_representation(
        training,
        configs,
    )

    training_vectors = transform_to_dataframe(
        representation,
        training,
    )

    validation_vectors = transform_to_dataframe(
        representation,
        validation,
    )

    training_ambf = pd.concat(
        [
            training[
                [
                    "machine_id",
                    "operating_condition",
                ]
            ].reset_index(drop=True),
            training_vectors.reset_index(drop=True),
        ],
        axis=1,
    )

    validation_ambf = pd.concat(
        [
            validation[
                [
                    "machine_id",
                    "operating_condition",
                ]
            ].reset_index(drop=True),
            validation_vectors.reset_index(drop=True),
        ],
        axis=1,
    )

    # ---------------------------------------------------------
    # Healthy reference
    # ---------------------------------------------------------

    baseline = fit_context_conditioned_baseline(
        training_ambf,
        machine_id=MACHINE_ID,
    )

    adapter = BaselineAdapter(
        baseline=baseline,
        policy=AdaptationPolicy(
            max_reference_distance=1.0,
            update_rate=0.05,
        ),
    )

    print()
    print("Adaptation policy:")
    print(
        f"  Maximum reference distance: "
        f"{adapter.policy.max_reference_distance}"
    )
    print(
        f"  Update rate: "
        f"{adapter.policy.update_rate}"
    )

    # ---------------------------------------------------------
    # Find one validation observation
    # ---------------------------------------------------------

    row_index = 0

    row = validation_ambf.iloc[
        row_index
    ]

    condition = str(
        row["operating_condition"]
    )

    print()
    print("Validation observation:")
    print(f"  Operating condition: {condition}")

    # ---------------------------------------------------------
    # Test rejection of an untrusted observation
    # ---------------------------------------------------------

    modality = "mechanical"

    columns = sorted(
        [
            column
            for column in validation_ambf.columns
            if column.startswith(
                f"ambf_{modality}_"
            )
        ],
        key=lambda column: int(
            column.rsplit("_", 1)[-1]
        ),
    )

    values = row[
        columns
    ].to_numpy(dtype=float)

    reference = baseline.get_condition(
        condition
    )[modality]

    distance = float(
        calculate_modality_distance(
            values.reshape(1, -1),
            reference,
        )[0]
    )

    rejected = adapter.update(
        operating_condition=condition,
        modality=modality,
        values=values,
        distance=distance,
        trusted=False,
    )

    print()
    print("Untrusted observation:")
    print(
        f"  Distance: {distance:.6f}"
    )
    print(
        f"  Eligible: {rejected.eligible}"
    )
    print(
        f"  Reason: {rejected.reason}"
    )

    if rejected.eligible:
        raise AssertionError(
            "Untrusted observation was incorrectly "
            "allowed to adapt the baseline."
        )

    if adapter.history:
        raise AssertionError(
            "Rejected observation modified adaptation history."
        )

    # ---------------------------------------------------------
    # Test accepted trusted observation
    # ---------------------------------------------------------

    accepted = adapter.update(
        operating_condition=condition,
        modality=modality,
        values=values,
        distance=distance,
        trusted=True,
    )

    print()
    print("Trusted observation:")
    print(
        f"  Distance: {distance:.6f}"
    )
    print(
        f"  Eligible: {accepted.eligible}"
    )
    print(
        f"  Reason: {accepted.reason}"
    )

    if distance <= adapter.policy.max_reference_distance:
        if not accepted.eligible:
            raise AssertionError(
                "Trusted observation below the reference "
                "limit was unexpectedly rejected."
            )

        if len(adapter.history) != 1:
            raise AssertionError(
                "Accepted adaptation was not recorded."
            )

    # ---------------------------------------------------------
    # Test contamination protection
    # ---------------------------------------------------------

    extreme_values = (
        values + 100.0
    )

    extreme_distance = float(
        calculate_modality_distance(
            extreme_values.reshape(1, -1),
            reference,
        )[0]
    )

    rejected_extreme = adapter.update(
        operating_condition=condition,
        modality=modality,
        values=extreme_values,
        distance=extreme_distance,
        trusted=True,
    )

    print()
    print("Extreme observation:")
    print(
        f"  Distance: {extreme_distance:.6f}"
    )
    print(
        f"  Eligible: {rejected_extreme.eligible}"
    )
    print(
        f"  Reason: {rejected_extreme.reason}"
    )

    if extreme_distance > adapter.policy.max_reference_distance:
        if rejected_extreme.eligible:
            raise AssertionError(
                "Extreme observation incorrectly "
                "passed adaptation protection."
            )

    print()
    print("Adaptation history:")

    print(
        adapter.history_dataframe().to_string(
            index=False
        )
    )

    print()
    print("=" * 78)
    print("AMBF BASELINE ADAPTATION TEST PASSED")
    print("=" * 78)


if __name__ == "__main__":
    main()