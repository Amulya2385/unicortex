from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


MODALITIES = (
    "mechanical",
    "electrical",
    "vibration",
)


@dataclass(frozen=True)
class BaselineStatistics:
    """
    Statistical healthy reference for one AMBF modality
    under one operating condition.
    """

    modality: str
    operating_condition: str
    n_observations: int
    center: np.ndarray
    scale: np.ndarray

    def __post_init__(self) -> None:
        if self.modality not in MODALITIES:
            raise ValueError(
                f"Unknown modality: {self.modality!r}."
            )

        if self.n_observations <= 0:
            raise ValueError(
                "n_observations must be greater than zero."
            )

        center = np.asarray(self.center, dtype=float)
        scale = np.asarray(self.scale, dtype=float)

        if center.ndim != 1:
            raise ValueError(
                "center must be a one-dimensional vector."
            )

        if scale.ndim != 1:
            raise ValueError(
                "scale must be a one-dimensional vector."
            )

        if center.shape != scale.shape:
            raise ValueError(
                "center and scale must have identical shapes."
            )

        if not np.all(np.isfinite(center)):
            raise ValueError(
                "center contains non-finite values."
            )

        if not np.all(np.isfinite(scale)):
            raise ValueError(
                "scale contains non-finite values."
            )

        if np.any(scale <= 0):
            raise ValueError(
                "scale values must be strictly positive."
            )


@dataclass
class ContextConditionedBaseline:
    """
    Machine-specific healthy AMBF baseline.

    Each operating condition receives an independent healthy
    reference. This prevents normal operating-condition changes
    from being collapsed into one universal machine reference.
    """

    machine_id: str
    baselines: dict[
        str,
        dict[str, BaselineStatistics],
    ]

    baseline_version: str = "ambf-baseline-v1"

    def conditions(self) -> tuple[str, ...]:
        return tuple(sorted(self.baselines))

    def get_condition(
        self,
        operating_condition: str,
    ) -> dict[str, BaselineStatistics]:
        try:
            return self.baselines[
                operating_condition
            ]
        except KeyError as exc:
            raise KeyError(
                f"No healthy AMBF baseline exists for "
                f"operating condition "
                f"{operating_condition!r}."
            ) from exc

    def summary(self) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []

        for condition in self.conditions():
            for modality in MODALITIES:
                statistics = self.baselines[
                    condition
                ][modality]

                rows.append(
                    {
                        "machine_id": self.machine_id,
                        "operating_condition": condition,
                        "modality": modality,
                        "n_observations": (
                            statistics.n_observations
                        ),
                        "dimensions": len(
                            statistics.center
                        ),
                        "baseline_version": (
                            self.baseline_version
                        ),
                    }
                )

        return pd.DataFrame(rows)


def _validate_representation_columns(
    frame: pd.DataFrame,
) -> None:
    for modality in MODALITIES:
        prefix = f"ambf_{modality}_"

        columns = [
            column
            for column in frame.columns
            if column.startswith(prefix)
        ]

        if not columns:
            raise ValueError(
                f"No AMBF columns found for modality "
                f"{modality!r}."
            )

        for column in columns:
            values = frame[column].to_numpy(
                dtype=float
            )

            if not np.all(np.isfinite(values)):
                raise ValueError(
                    f"Non-finite values found in "
                    f"column {column!r}."
                )


def _get_modality_columns(
    frame: pd.DataFrame,
    modality: str,
) -> list[str]:
    prefix = f"ambf_{modality}_"

    columns = [
        column
        for column in frame.columns
        if column.startswith(prefix)
    ]

    if not columns:
        raise ValueError(
            f"No AMBF columns found for modality "
            f"{modality!r}."
        )

    return sorted(
        columns,
        key=lambda column: int(
            column.rsplit("_", 1)[-1]
        ),
    )


def _robust_scale(
    values: np.ndarray,
) -> np.ndarray:
    """
    Estimate per-dimension healthy variability.

    MAD is used instead of standard deviation because the healthy
    reference should not be dominated by isolated extreme windows.
    A small numerical floor prevents zero-variance dimensions from
    producing invalid downstream distances.
    """

    median = np.median(
        values,
        axis=0,
    )

    mad = np.median(
        np.abs(values - median),
        axis=0,
    )

    scale = 1.4826 * mad

    standard_deviation = np.std(
        values,
        axis=0,
        ddof=1,
    ) if len(values) > 1 else np.zeros(
        values.shape[1]
    )

    scale = np.where(
        scale > 1e-12,
        scale,
        standard_deviation,
    )

    scale = np.where(
        scale > 1e-12,
        scale,
        1.0,
    )

    return scale


def fit_context_conditioned_baseline(
    frame: pd.DataFrame,
    *,
    machine_id: str,
) -> ContextConditionedBaseline:
    """
    Fit a healthy machine-specific AMBF baseline.

    Expected input:
        AMBF-transformed behavioural observations.

    Required columns:
        machine_id
        operating_condition
        ambf_<modality>_<dimension>

    Important:
        The caller must provide ONLY healthy reference/training
        measurements. Validation or future test measurements must
        never be used when fitting the baseline.
    """

    if frame.empty:
        raise ValueError(
            "Cannot fit a baseline on an empty dataset."
        )

    required_columns = {
        "machine_id",
        "operating_condition",
    }

    missing = required_columns.difference(
        frame.columns
    )

    if missing:
        raise ValueError(
            f"Missing required baseline columns: "
            f"{sorted(missing)}"
        )

    machine_ids = set(
        frame["machine_id"].astype(str).unique()
    )

    if machine_ids != {str(machine_id)}:
        raise ValueError(
            "Baseline input contains observations from "
            f"machines {sorted(machine_ids)}, but "
            f"machine_id={machine_id!r} was requested."
        )

    _validate_representation_columns(frame)

    baselines: dict[
        str,
        dict[str, BaselineStatistics],
    ] = {}

    for operating_condition, condition_frame in (
        frame.groupby(
            "operating_condition",
            sort=True,
        )
    ):
        modality_baselines: dict[
            str,
            BaselineStatistics,
        ] = {}

        for modality in MODALITIES:
            columns = _get_modality_columns(
                condition_frame,
                modality,
            )

            values = condition_frame[
                columns
            ].to_numpy(dtype=float)

            if values.ndim != 2:
                raise ValueError(
                    f"Invalid representation matrix "
                    f"for modality {modality!r}."
                )

            if len(values) == 0:
                raise ValueError(
                    f"No observations for modality "
                    f"{modality!r} under "
                    f"{operating_condition!r}."
                )

            center = np.median(
                values,
                axis=0,
            )

            scale = _robust_scale(values)

            modality_baselines[modality] = (
                BaselineStatistics(
                    modality=modality,
                    operating_condition=str(
                        operating_condition
                    ),
                    n_observations=len(values),
                    center=center,
                    scale=scale,
                )
            )

        baselines[
            str(operating_condition)
        ] = modality_baselines

    return ContextConditionedBaseline(
        machine_id=str(machine_id),
        baselines=baselines,
    )


def calculate_standardized_deviation(
    values: np.ndarray,
    baseline: BaselineStatistics,
) -> np.ndarray:
    """
    Calculate per-dimension standardized deviation from
    a healthy AMBF reference.

    This is a reusable primitive for Sprint 3.

    It does NOT assign anomaly states.
    """

    values = np.asarray(
        values,
        dtype=float,
    )

    if values.ndim == 1:
        values = values.reshape(1, -1)

    if values.ndim != 2:
        raise ValueError(
            "values must be a one- or two-dimensional array."
        )

    center = baseline.center
    scale = baseline.scale

    if values.shape[1] != len(center):
        raise ValueError(
            "Representation dimensionality does not match "
            "the baseline dimensionality."
        )

    if not np.all(np.isfinite(values)):
        raise ValueError(
            "values contains non-finite values."
        )

    return np.abs(
        (values - center) / scale
    )


def calculate_modality_distance(
    values: np.ndarray,
    baseline: BaselineStatistics,
) -> np.ndarray:
    """
    Calculate RMS standardized deviation for a modality.

    The result is one scalar distance per observation.

    This is intentionally a continuous behavioural distance.
    It is NOT an anomaly threshold or classification.
    """

    standardized = calculate_standardized_deviation(
        values,
        baseline,
    )

    return np.sqrt(
        np.mean(
            standardized ** 2,
            axis=1,
        )
    )