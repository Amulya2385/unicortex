from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# AMBF modality definitions
# ---------------------------------------------------------------------------

MODALITY_FEATURES: dict[str, tuple[str, ...]] = {
    "mechanical": (
        "force_mean",
        "force_std",
        "force_min",
        "force_max",
        "speed_mean",
        "speed_std",
        "speed_min",
        "speed_max",
        "torque_mean",
        "torque_std",
        "torque_min",
        "torque_max",
    ),
    "electrical": (
        "phase_current_1_mean",
        "phase_current_1_rms",
        "phase_current_1_std",
        "phase_current_1_peak_to_peak",
        "phase_current_2_mean",
        "phase_current_2_rms",
        "phase_current_2_std",
        "phase_current_2_peak_to_peak",
    ),
    "vibration": (
        "vibration_1_rms",
        "vibration_1_std",
        "vibration_1_peak_absolute",
        "vibration_1_peak_to_peak",
        "vibration_1_crest_factor",
        "vibration_1_kurtosis",
        "vibration_1_skewness",
        "vibration_1_dominant_frequency_hz",
        "vibration_1_spectral_centroid_hz",
        "vibration_1_spectral_bandwidth_hz",
        "vibration_1_spectral_entropy",
        "vibration_1_spectral_energy",
    ),
}


@dataclass(frozen=True)
class ModalityRepresentationConfig:
    """
    Configuration for one AMBF modality representation.

    n_components is intentionally explicit rather than hidden so that
    representation dimensionality remains reproducible and auditable.
    """

    modality: str
    n_components: int

    def __post_init__(self) -> None:
        if self.modality not in MODALITY_FEATURES:
            raise ValueError(
                f"Unknown AMBF modality: {self.modality!r}. "
                f"Expected one of {tuple(MODALITY_FEATURES)}."
            )

        feature_count = len(MODALITY_FEATURES[self.modality])

        if not 1 <= self.n_components <= feature_count:
            raise ValueError(
                f"n_components={self.n_components} is invalid for "
                f"{self.modality!r}. Expected 1..{feature_count}."
            )


@dataclass
class ModalityRepresentation:
    """
    Fitted representation model for one AMBF modality.

    The scaler and PCA objects are retained so the exact fitted
    transformation can be applied consistently to future observations.
    """

    modality: str
    features: tuple[str, ...]
    scaler: StandardScaler
    projector: PCA

    @property
    def n_input_features(self) -> int:
        return len(self.features)

    @property
    def n_components(self) -> int:
        return int(self.projector.n_components_)

    @property
    def explained_variance_ratio(self) -> np.ndarray:
        return self.projector.explained_variance_ratio_.copy()

    @property
    def cumulative_explained_variance(self) -> float:
        return float(
            np.sum(self.projector.explained_variance_ratio_)
        )

    def transform(
        self,
        frame: pd.DataFrame,
    ) -> np.ndarray:
        """
        Transform observations using the fitted modality representation.
        """

        _validate_required_columns(
            frame,
            self.features,
            context=f"modality '{self.modality}'",
        )

        matrix = frame.loc[:, self.features].to_numpy(
            dtype=float,
        )

        _validate_finite_matrix(
            matrix,
            context=f"modality '{self.modality}'",
        )

        standardized = self.scaler.transform(matrix)

        return self.projector.transform(standardized)


@dataclass
class AMBFRepresentation:
    """
    Complete multimodal AMBF representation.

    Each modality is represented independently before being concatenated
    into one fused behavioural representation.
    """

    modalities: dict[str, ModalityRepresentation]

    @property
    def dimensions(self) -> int:
        return sum(
            representation.n_components
            for representation in self.modalities.values()
        )

    @property
    def modality_dimensions(self) -> dict[str, int]:
        return {
            modality: representation.n_components
            for modality, representation in self.modalities.items()
        }

    @property
    def explained_variance(self) -> dict[str, float]:
        return {
            modality: representation.cumulative_explained_variance
            for modality, representation in self.modalities.items()
        }

    def transform(
        self,
        frame: pd.DataFrame,
    ) -> dict[str, np.ndarray]:
        """
        Transform observations into modality-specific AMBF vectors.
        """

        return {
            modality: representation.transform(frame)
            for modality, representation in self.modalities.items()
        }

    def transform_fused(
        self,
        frame: pd.DataFrame,
    ) -> np.ndarray:
        """
        Transform observations and concatenate modality representations.

        Ordering is deterministic and follows MODALITY_FEATURES.
        """

        representations = self.transform(frame)

        return np.concatenate(
            [
                representations[modality]
                for modality in MODALITY_FEATURES
            ],
            axis=1,
        )


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _validate_required_columns(
    frame: pd.DataFrame,
    columns: Sequence[str],
    *,
    context: str,
) -> None:
    missing = [
        column
        for column in columns
        if column not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns for {context}: {missing}"
        )


def _validate_finite_matrix(
    matrix: np.ndarray,
    *,
    context: str,
) -> None:
    if matrix.ndim != 2:
        raise ValueError(
            f"{context} matrix must be two-dimensional."
        )

    if not np.all(np.isfinite(matrix)):
        raise ValueError(
            f"{context} contains NaN or infinite values."
        )


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


def fit_modality_representation(
    frame: pd.DataFrame,
    config: ModalityRepresentationConfig,
) -> ModalityRepresentation:
    """
    Fit a standardized PCA representation for one modality.

    Important:
        This function must only receive training/reference observations.
        Validation/test observations must never be used during fitting.
    """

    features = MODALITY_FEATURES[config.modality]

    _validate_required_columns(
        frame,
        features,
        context=f"modality '{config.modality}'",
    )

    matrix = frame.loc[:, features].to_numpy(
        dtype=float,
    )

    _validate_finite_matrix(
        matrix,
        context=f"modality '{config.modality}'",
    )

    if len(frame) < config.n_components:
        raise ValueError(
            f"Not enough observations to fit {config.modality!r}: "
            f"{len(frame)} observations for "
            f"{config.n_components} components."
        )

    scaler = StandardScaler()
    standardized = scaler.fit_transform(matrix)

    projector = PCA(
        n_components=config.n_components,
        svd_solver="full",
        random_state=42,
    )

    projector.fit(standardized)

    return ModalityRepresentation(
        modality=config.modality,
        features=features,
        scaler=scaler,
        projector=projector,
    )


def fit_ambf_representation(
    frame: pd.DataFrame,
    configs: Sequence[ModalityRepresentationConfig],
) -> AMBFRepresentation:
    """
    Fit the complete multimodal AMBF representation.

    Each modality is fitted independently so that mechanical,
    electrical, and vibration behaviour retain separate semantic
    representations before fusion.
    """

    if frame.empty:
        raise ValueError(
            "Cannot fit AMBF representation on an empty dataset."
        )

    config_modalities = [
        config.modality
        for config in configs
    ]

    if len(set(config_modalities)) != len(config_modalities):
        raise ValueError(
            "Each AMBF modality may only be configured once."
        )

    expected_modalities = set(MODALITY_FEATURES)

    if set(config_modalities) != expected_modalities:
        raise ValueError(
            "AMBF representation requires configurations for exactly "
            f"these modalities: {tuple(MODALITY_FEATURES)}."
        )

    fitted = {
        config.modality: fit_modality_representation(
            frame,
            config,
        )
        for config in configs
    }

    # Preserve the canonical modality ordering.
    ordered = {
        modality: fitted[modality]
        for modality in MODALITY_FEATURES
    }

    return AMBFRepresentation(
        modalities=ordered,
    )


# ---------------------------------------------------------------------------
# Metadata / inspection
# ---------------------------------------------------------------------------


def representation_summary(
    representation: AMBFRepresentation,
) -> pd.DataFrame:
    """
    Return an auditable summary of the fitted AMBF representation.
    """

    rows: list[dict[str, Any]] = []

    for modality in MODALITY_FEATURES:
        fitted = representation.modalities[modality]

        rows.append(
            {
                "modality": modality,
                "original_features": fitted.n_input_features,
                "components": fitted.n_components,
                "explained_variance": (
                    fitted.cumulative_explained_variance
                ),
                "features": list(fitted.features),
            }
        )

    return pd.DataFrame(rows)


def transform_to_dataframe(
    representation: AMBFRepresentation,
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """
    Transform observations and return named AMBF dimensions.

    The returned DataFrame preserves the original row index.
    """

    transformed = representation.transform(frame)

    output: dict[str, np.ndarray] = {}

    for modality in MODALITY_FEATURES:
        vectors = transformed[modality]

        for index in range(vectors.shape[1]):
            output[
                f"ambf_{modality}_{index + 1}"
            ] = vectors[:, index]

    return pd.DataFrame(
        output,
        index=frame.index,
    )