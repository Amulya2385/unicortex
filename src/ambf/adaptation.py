from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.ambf.baseline import (
    BaselineStatistics,
    ContextConditionedBaseline,
    MODALITIES,
)


@dataclass(frozen=True)
class AdaptationPolicy:
    """
    Policy governing controlled healthy-reference adaptation.

    IMPORTANT
    ---------
    These parameters are adaptation-policy parameters.

    They are NOT anomaly thresholds and must not be interpreted
    as normal / drift / anomaly decision boundaries.

    Sprint 3 will establish anomaly methodology separately.
    """

    max_reference_distance: float = 1.0
    update_rate: float = 0.05
    minimum_observations: int = 1

    def __post_init__(self) -> None:
        if not np.isfinite(
            self.max_reference_distance
        ):
            raise ValueError(
                "max_reference_distance must be finite."
            )

        if self.max_reference_distance <= 0:
            raise ValueError(
                "max_reference_distance must be greater "
                "than zero."
            )

        if not np.isfinite(
            self.update_rate
        ):
            raise ValueError(
                "update_rate must be finite."
            )

        if not 0 < self.update_rate <= 1:
            raise ValueError(
                "update_rate must be in the interval (0, 1]."
            )

        if self.minimum_observations <= 0:
            raise ValueError(
                "minimum_observations must be greater "
                "than zero."
            )


@dataclass(frozen=True)
class AdaptationDecision:
    """
    Immutable decision describing whether an observation
    is eligible for baseline adaptation.
    """

    operating_condition: str
    modality: str
    eligible: bool
    distance: float
    reason: str


@dataclass(frozen=True)
class AdaptationRecord:
    """
    Immutable audit record for one accepted adaptation.
    """

    operating_condition: str
    modality: str

    previous_observations: int
    new_observations: int

    distance: float
    update_rate: float

    previous_center: np.ndarray
    new_center: np.ndarray

    previous_scale: np.ndarray
    new_scale: np.ndarray


@dataclass
class BaselineAdapter:
    """
    Controlled stateful adapter for a context-conditioned
    healthy AMBF baseline.

    Design principle
    ---------------

    The adapter never mutates an existing BaselineStatistics
    object.

    Because BaselineStatistics is immutable, every accepted
    adaptation creates a new BaselineStatistics instance.

    The ContextConditionedBaseline is then rebuilt with a
    copied baseline mapping.

    Rejected observations leave the current baseline unchanged.
    """

    baseline: ContextConditionedBaseline
    policy: AdaptationPolicy

    history: list[AdaptationRecord] = field(
        default_factory=list
    )

    def _validate_modality(
        self,
        modality: str,
    ) -> None:
        if modality not in MODALITIES:
            raise ValueError(
                f"Unknown modality: {modality!r}. "
                f"Expected one of {MODALITIES}."
            )

    def _get_statistics(
        self,
        *,
        operating_condition: str,
        modality: str,
    ) -> BaselineStatistics:
        """
        Retrieve the current immutable statistics object.
        """

        self._validate_modality(
            modality
        )

        condition_baseline = (
            self.baseline.get_condition(
                operating_condition
            )
        )

        try:
            return condition_baseline[
                modality
            ]
        except KeyError as exc:
            raise KeyError(
                f"No baseline statistics exist for "
                f"modality {modality!r} under "
                f"operating condition "
                f"{operating_condition!r}."
            ) from exc

    @staticmethod
    def _validate_observation(
        values: np.ndarray,
        expected_shape: tuple[int, ...],
    ) -> np.ndarray:
        """
        Validate and normalize one AMBF observation.
        """

        observation = np.asarray(
            values,
            dtype=float,
        ).reshape(-1)

        if observation.shape != expected_shape:
            raise ValueError(
                "Observation dimensionality "
                f"{observation.shape} does not match "
                f"baseline dimensionality "
                f"{expected_shape}."
            )

        if not np.all(
            np.isfinite(observation)
        ):
            raise ValueError(
                "Observation contains non-finite values."
            )

        return observation

    def evaluate(
        self,
        *,
        operating_condition: str,
        modality: str,
        values: np.ndarray,
        distance: float,
        trusted: bool,
    ) -> AdaptationDecision:
        """
        Determine whether an observation is eligible.

        This method is side-effect free.

        No baseline state is changed.
        """

        self._validate_modality(
            modality
        )

        if (
            operating_condition
            not in self.baseline.baselines
        ):
            return AdaptationDecision(
                operating_condition=operating_condition,
                modality=modality,
                eligible=False,
                distance=float(distance),
                reason="unknown_operating_condition",
            )

        if not trusted:
            return AdaptationDecision(
                operating_condition=operating_condition,
                modality=modality,
                eligible=False,
                distance=float(distance),
                reason="observation_not_trusted",
            )

        if not np.isfinite(distance):
            return AdaptationDecision(
                operating_condition=operating_condition,
                modality=modality,
                eligible=False,
                distance=float(distance),
                reason="non_finite_distance",
            )

        statistics = self._get_statistics(
            operating_condition=operating_condition,
            modality=modality,
        )

        try:
            self._validate_observation(
                values,
                statistics.center.shape,
            )
        except ValueError as exc:
            return AdaptationDecision(
                operating_condition=operating_condition,
                modality=modality,
                eligible=False,
                distance=float(distance),
                reason=f"invalid_observation: {exc}",
            )

        if (
            statistics.n_observations
            < self.policy.minimum_observations
        ):
            return AdaptationDecision(
                operating_condition=operating_condition,
                modality=modality,
                eligible=False,
                distance=float(distance),
                reason=(
                    "insufficient_reference_observations"
                ),
            )

        if (
            distance
            > self.policy.max_reference_distance
        ):
            return AdaptationDecision(
                operating_condition=operating_condition,
                modality=modality,
                eligible=False,
                distance=float(distance),
                reason=(
                    "distance_above_reference_limit"
                ),
            )

        return AdaptationDecision(
            operating_condition=operating_condition,
            modality=modality,
            eligible=True,
            distance=float(distance),
            reason="eligible",
        )

    def _create_updated_statistics(
        self,
        *,
        previous: BaselineStatistics,
        observation: np.ndarray,
    ) -> BaselineStatistics:
        """
        Create a new immutable BaselineStatistics object.

        The previous statistics object is never modified.
        """

        alpha = self.policy.update_rate

        previous_center = (
            np.asarray(
                previous.center,
                dtype=float,
            ).copy()
        )

        previous_scale = (
            np.asarray(
                previous.scale,
                dtype=float,
            ).copy()
        )

        new_center = (
            (1.0 - alpha)
            * previous_center
            + alpha
            * observation
        )

        residual = np.abs(
            observation - new_center
        )

        # Conservative scale adaptation.
        #
        # Prevents the scale from collapsing too aggressively
        # after a single observation.
        candidate_scale = np.maximum(
            residual,
            previous_scale * 0.5,
        )

        new_scale = (
            (1.0 - alpha)
            * previous_scale
            + alpha
            * candidate_scale
        )

        # Numerical protection only.
        #
        # This is not a domain threshold.
        new_scale = np.maximum(
            new_scale,
            1e-12,
        )

        return BaselineStatistics(
            modality=previous.modality,
            operating_condition=(
                previous.operating_condition
            ),
            n_observations=(
                previous.n_observations + 1
            ),
            center=new_center,
            scale=new_scale,
        )

    def _create_updated_baseline(
        self,
        *,
        operating_condition: str,
        modality: str,
        updated_statistics: BaselineStatistics,
    ) -> ContextConditionedBaseline:
        """
        Construct a new ContextConditionedBaseline without
        mutating the current nested baseline mapping.
        """

        new_baselines: dict[
            str,
            dict[str, BaselineStatistics],
        ] = {}

        for condition, modality_baselines in (
            self.baseline.baselines.items()
        ):
            new_baselines[
                condition
            ] = dict(
                modality_baselines
            )

        new_baselines[
            operating_condition
        ][modality] = updated_statistics

        return ContextConditionedBaseline(
            machine_id=self.baseline.machine_id,
            baselines=new_baselines,
            baseline_version=self.baseline.baseline_version,
        )

    def update(
        self,
        *,
        operating_condition: str,
        modality: str,
        values: np.ndarray,
        distance: float,
        trusted: bool,
    ) -> AdaptationDecision:
        """
        Evaluate and, if eligible, perform one controlled
        baseline adaptation.

        State transition:

            Current baseline
                    |
                    v
              Eligibility
               /       \
          rejected     accepted
             |             |
          unchanged     new baseline
                           |
                           v
                      audit record
        """

        decision = self.evaluate(
            operating_condition=operating_condition,
            modality=modality,
            values=values,
            distance=distance,
            trusted=trusted,
        )

        if not decision.eligible:
            return decision

        previous = self._get_statistics(
            operating_condition=operating_condition,
            modality=modality,
        )

        observation = self._validate_observation(
            values,
            previous.center.shape,
        )

        updated = (
            self._create_updated_statistics(
                previous=previous,
                observation=observation,
            )
        )

        updated_baseline = (
            self._create_updated_baseline(
                operating_condition=operating_condition,
                modality=modality,
                updated_statistics=updated,
            )
        )

        # Atomic state replacement:
        #
        # The adapter changes state only after the complete
        # replacement baseline has been successfully built.
        self.baseline = updated_baseline

        self.history.append(
            AdaptationRecord(
                operating_condition=(
                    operating_condition
                ),
                modality=modality,
                previous_observations=(
                    previous.n_observations
                ),
                new_observations=(
                    updated.n_observations
                ),
                distance=float(distance),
                update_rate=(
                    self.policy.update_rate
                ),
                previous_center=(
                    previous.center.copy()
                ),
                new_center=(
                    updated.center.copy()
                ),
                previous_scale=(
                    previous.scale.copy()
                ),
                new_scale=(
                    updated.scale.copy()
                ),
            )
        )

        return decision

    def history_dataframe(
        self,
    ) -> pd.DataFrame:
        """
        Return the complete adaptation audit history.

        Vector-valued fields are retained rather than reduced
        to invented scalar summaries.
        """

        if not self.history:
            return pd.DataFrame(
                columns=[
                    "operating_condition",
                    "modality",
                    "previous_observations",
                    "new_observations",
                    "distance",
                    "update_rate",
                    "previous_center",
                    "new_center",
                    "previous_scale",
                    "new_scale",
                ]
            )

        return pd.DataFrame(
            [
                {
                    "operating_condition": (
                        record.operating_condition
                    ),
                    "modality": record.modality,
                    "previous_observations": (
                        record.previous_observations
                    ),
                    "new_observations": (
                        record.new_observations
                    ),
                    "distance": record.distance,
                    "update_rate": record.update_rate,
                    "previous_center": (
                        record.previous_center.tolist()
                    ),
                    "new_center": (
                        record.new_center.tolist()
                    ),
                    "previous_scale": (
                        record.previous_scale.tolist()
                    ),
                    "new_scale": (
                        record.new_scale.tolist()
                    ),
                }
                for record in self.history
            ]
        )

    def adaptation_count(self) -> int:
        """
        Number of accepted adaptations.
        """

        return len(self.history)

    def current_baseline(
        self,
    ) -> ContextConditionedBaseline:
        """
        Return the adapter's current baseline state.
        """

        return self.baseline