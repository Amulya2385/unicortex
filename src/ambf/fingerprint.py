from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.ambf.representation import (
    AMBFRepresentation,
    MODALITY_FEATURES,
)


FINGERPRINT_VERSION = "ambf-fingerprint-v1"


@dataclass(frozen=True)
class AMBFBehaviouralFingerprint:
    """
    Immutable AMBF behavioural fingerprint for one real
    behavioural window.

    The fingerprint represents observed machine behaviour.

    It does NOT assign:
        - normal / drift / anomaly states
        - severity
        - maintenance recommendations
        - confidence scores

    Those belong to later UniCortex stages.
    """

    machine_id: str
    measurement_id: int
    source_file: str

    operating_condition: str

    window_id: str
    window_index: int

    window_start_time: float
    window_end_time: float
    window_center_time: float

    modality_vectors: Mapping[str, np.ndarray]
    fused_vector: np.ndarray

    representation_version: str
    fingerprint_version: str = FINGERPRINT_VERSION

    def __post_init__(self) -> None:
        if not self.machine_id.strip():
            raise ValueError(
                "machine_id must not be empty."
            )

        if self.measurement_id < 0:
            raise ValueError(
                "measurement_id must be non-negative."
            )

        if not self.source_file.strip():
            raise ValueError(
                "source_file must not be empty."
            )

        if not self.operating_condition.strip():
            raise ValueError(
                "operating_condition must not be empty."
            )

        if not self.window_id.strip():
            raise ValueError(
                "window_id must not be empty."
            )

        if self.window_index < 0:
            raise ValueError(
                "window_index must be non-negative."
            )

        for name, value in (
            (
                "window_start_time",
                self.window_start_time,
            ),
            (
                "window_end_time",
                self.window_end_time,
            ),
            (
                "window_center_time",
                self.window_center_time,
            ),
        ):
            if not np.isfinite(value):
                raise ValueError(
                    f"{name} must be finite."
                )

        if (
            self.window_end_time
            <= self.window_start_time
        ):
            raise ValueError(
                "window_end_time must be greater "
                "than window_start_time."
            )

        expected_center = (
            self.window_start_time
            + self.window_end_time
        ) / 2.0

        if not np.isclose(
            self.window_center_time,
            expected_center,
            rtol=0.0,
            atol=1e-9,
        ):
            raise ValueError(
                "window_center_time must equal the "
                "midpoint of the window boundaries."
            )

        expected_modalities = set(
            MODALITY_FEATURES
        )

        actual_modalities = set(
            self.modality_vectors
        )

        if actual_modalities != expected_modalities:
            raise ValueError(
                "Fingerprint must contain exactly "
                f"these modalities: "
                f"{tuple(MODALITY_FEATURES)}."
            )

        fused = np.asarray(
            self.fused_vector,
            dtype=float,
        ).reshape(-1)

        if not np.all(
            np.isfinite(fused)
        ):
            raise ValueError(
                "fused_vector contains non-finite values."
            )

        modality_dimensions = 0

        for modality in MODALITY_FEATURES:
            vector = np.asarray(
                self.modality_vectors[modality],
                dtype=float,
            ).reshape(-1)

            if vector.size == 0:
                raise ValueError(
                    f"{modality} fingerprint vector "
                    "must not be empty."
                )

            if not np.all(
                np.isfinite(vector)
            ):
                raise ValueError(
                    f"{modality} fingerprint vector "
                    "contains non-finite values."
                )

            modality_dimensions += vector.size

        if fused.size != modality_dimensions:
            raise ValueError(
                "Fused fingerprint dimensionality "
                f"{fused.size} does not match "
                f"the sum of modality dimensions "
                f"{modality_dimensions}."
            )

    @property
    def dimensions(self) -> int:
        """Total fused AMBF dimensions."""

        return int(
            np.asarray(
                self.fused_vector
            ).size
        )

    @property
    def modality_dimensions(
        self,
    ) -> dict[str, int]:
        """Return AMBF dimensions by modality."""

        return {
            modality: int(
                np.asarray(
                    self.modality_vectors[modality]
                ).size
            )
            for modality in MODALITY_FEATURES
        }

    def vector(self) -> np.ndarray:
        """Return a defensive copy of the fused vector."""

        return np.asarray(
            self.fused_vector,
            dtype=float,
        ).copy()

    def modality_vector(
        self,
        modality: str,
    ) -> np.ndarray:
        """Return a defensive copy of one modality vector."""

        if modality not in MODALITY_FEATURES:
            raise ValueError(
                f"Unknown modality: {modality!r}."
            )

        return np.asarray(
            self.modality_vectors[modality],
            dtype=float,
        ).copy()

    def to_record(self) -> dict[str, Any]:
        """
        Convert the fingerprint into a flat,
        serializable record.
        """

        record: dict[str, Any] = {
            "machine_id": self.machine_id,
            "measurement_id": self.measurement_id,
            "source_file": self.source_file,
            "operating_condition": (
                self.operating_condition
            ),
            "window_id": self.window_id,
            "window_index": self.window_index,
            "window_start_time": (
                self.window_start_time
            ),
            "window_end_time": (
                self.window_end_time
            ),
            "window_center_time": (
                self.window_center_time
            ),
            "representation_version": (
                self.representation_version
            ),
            "fingerprint_version": (
                self.fingerprint_version
            ),
            "fingerprint_dimensions": self.dimensions,
        }

        for modality in MODALITY_FEATURES:
            vector = self.modality_vector(
                modality
            )

            for index, value in enumerate(
                vector,
                start=1,
            ):
                record[
                    f"ambf_{modality}_{index}"
                ] = float(value)

        return record


@dataclass(frozen=True)
class AMBFFingerprintBatch:
    """Immutable collection of AMBF fingerprints."""

    fingerprints: tuple[
        AMBFBehaviouralFingerprint,
        ...
    ]

    @property
    def size(self) -> int:
        return len(self.fingerprints)

    @property
    def dimensions(self) -> int:
        if not self.fingerprints:
            return 0

        dimensions = {
            fingerprint.dimensions
            for fingerprint in self.fingerprints
        }

        if len(dimensions) != 1:
            raise ValueError(
                "Fingerprint batch contains inconsistent "
                "AMBF dimensionalities."
            )

        return dimensions.pop()

    def to_dataframe(self) -> pd.DataFrame:
        if not self.fingerprints:
            return pd.DataFrame()

        return pd.DataFrame(
            [
                fingerprint.to_record()
                for fingerprint in self.fingerprints
            ]
        )


REQUIRED_COLUMNS = (
    "machine_id",
    "measurement_id",
    "source_file",
    "operating_condition",
    "window_id",
    "window_index",
    "window_start_time",
    "window_end_time",
    "window_center_time",
)


def _validate_required_columns(
    frame: pd.DataFrame,
) -> None:
    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in frame.columns
    ]

    if missing:
        raise ValueError(
            "Missing required fingerprint columns: "
            f"{missing}"
        )


def _resolve_measurement_id(
    value: Any,
) -> int:
    numeric = float(value)

    if not np.isfinite(numeric):
        raise ValueError(
            "measurement_id must be finite."
        )

    if not numeric.is_integer():
        raise ValueError(
            "measurement_id must contain integer values."
        )

    return int(numeric)


def _resolve_window_index(
    value: Any,
) -> int:
    numeric = float(value)

    if not np.isfinite(numeric):
        raise ValueError(
            "window_index must be finite."
        )

    if not numeric.is_integer():
        raise ValueError(
            "window_index must contain integer values."
        )

    return int(numeric)


def _validate_window_metadata(
    row: pd.Series,
) -> tuple[float, float, float]:
    start = float(
        row["window_start_time"]
    )

    end = float(
        row["window_end_time"]
    )

    center = float(
        row["window_center_time"]
    )

    if not all(
        np.isfinite(value)
        for value in (start, end, center)
    ):
        raise ValueError(
            "Window timing contains non-finite values."
        )

    if end <= start:
        raise ValueError(
            "window_end_time must be greater "
            "than window_start_time."
        )

    expected_center = (
        start + end
    ) / 2.0

    if not np.isclose(
        center,
        expected_center,
        rtol=0.0,
        atol=1e-9,
    ):
        raise ValueError(
            "window_center_time does not match "
            "the actual window boundaries."
        )

    return start, end, center


def generate_fingerprint(
    representation: AMBFRepresentation,
    frame: pd.DataFrame,
    *,
    representation_version: str,
) -> AMBFFingerprintBatch:
    """
    Generate AMBF fingerprints from real behavioural data.

    The representation must already be fitted.

    This function:
        - transforms real observations;
        - preserves real provenance;
        - preserves modality-specific AMBF vectors;
        - produces the fused AMBF vector.

    This function does NOT:
        - fit PCA;
        - fit a healthy baseline;
        - calculate anomaly labels;
        - generate health scores;
        - fabricate missing metadata.
    """

    if frame.empty:
        raise ValueError(
            "Cannot generate fingerprints from "
            "an empty dataframe."
        )

    _validate_required_columns(
        frame
    )

    if not representation_version.strip():
        raise ValueError(
            "representation_version must not be empty."
        )

    transformed = representation.transform(
        frame
    )

    fused = representation.transform_fused(
        frame
    )

    if fused.shape[0] != len(frame):
        raise ValueError(
            "Fused AMBF row count does not match "
            "the input dataframe."
        )

    fingerprints: list[
        AMBFBehaviouralFingerprint
    ] = []

    for position, (
        _,
        row,
    ) in enumerate(
        frame.iterrows()
    ):
        measurement_id = (
            _resolve_measurement_id(
                row["measurement_id"]
            )
        )

        window_index = (
            _resolve_window_index(
                row["window_index"]
            )
        )

        start, end, center = (
            _validate_window_metadata(
                row
            )
        )

        modality_vectors = {
            modality: np.asarray(
                transformed[modality][
                    position
                ],
                dtype=float,
            ).copy()
            for modality in MODALITY_FEATURES
        }

        fused_vector = np.asarray(
            fused[position],
            dtype=float,
        ).copy()

        fingerprints.append(
            AMBFBehaviouralFingerprint(
                machine_id=str(
                    row["machine_id"]
                ),
                measurement_id=measurement_id,
                source_file=str(
                    row["source_file"]
                ),
                operating_condition=str(
                    row["operating_condition"]
                ),
                window_id=str(
                    row["window_id"]
                ),
                window_index=window_index,
                window_start_time=start,
                window_end_time=end,
                window_center_time=center,
                modality_vectors=(
                    modality_vectors
                ),
                fused_vector=fused_vector,
                representation_version=(
                    representation_version
                ),
            )
        )

    return AMBFFingerprintBatch(
        fingerprints=tuple(
            fingerprints
        )
    )