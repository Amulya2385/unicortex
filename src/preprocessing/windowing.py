from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


# ---------------------------------------------------------------------
# Signal groups
# ---------------------------------------------------------------------

BEHAVIOURAL_SIGNALS = {
    "vibration_1",
    "phase_current_1",
    "phase_current_2",
    "speed",
    "torque",
    "force",
}

SLOW_CONTEXT_SIGNALS = {
    "temp_2_bearing_module",
}


@dataclass(frozen=True)
class WindowConfig:
    """
    Configuration for temporal behavioural windows.

    Time is specified in seconds rather than samples so that
    signals with different native sampling rates can be processed
    without resampling.
    """

    window_seconds: float = 1.0
    step_seconds: float = 0.5

    def __post_init__(self) -> None:

        if self.window_seconds <= 0:
            raise ValueError(
                "window_seconds must be greater than zero."
            )

        if self.step_seconds <= 0:
            raise ValueError(
                "step_seconds must be greater than zero."
            )

        if self.step_seconds > self.window_seconds:
            raise ValueError(
                "step_seconds cannot be greater than "
                "window_seconds."
            )


@dataclass
class SignalWindow:
    """
    One temporal window extracted from one signal.

    The sample interval follows the half-open convention:

        [start_sample, end_sample)

    Therefore end_sample itself is not included.
    """

    signal_name: str
    window_index: int

    start_time: float
    end_time: float

    start_sample: int
    end_sample: int

    values: np.ndarray

    sampling_rate_hz: float | None
    raster: str | None
    device: str | None


def _validate_signal(
    values: np.ndarray,
    time: np.ndarray,
    signal_name: str,
) -> None:
    """
    Validate the basic structural integrity of a signal.
    """

    if len(values) != len(time):
        raise ValueError(
            f"Signal '{signal_name}' has mismatched "
            f"values/time lengths: "
            f"{len(values)} vs {len(time)}."
        )

    if len(values) == 0:
        return

    if len(time) < 2:
        raise ValueError(
            f"Signal '{signal_name}' must contain at least "
            "two time samples."
        )

    differences = np.diff(time)

    if np.any(differences <= 0):
        raise ValueError(
            f"Signal '{signal_name}' has a non-monotonic "
            "or duplicate time axis."
        )


def create_signal_windows(
    signal: dict[str, Any],
    signal_name: str,
    config: WindowConfig,
) -> list[SignalWindow]:
    """
    Create complete overlapping temporal windows for one signal.

    Important properties:

    - No resampling.
    - Native timestamps are preserved.
    - Window boundaries are defined in seconds.
    - Sample extraction uses [start_sample, end_sample).
    - Only complete windows are returned.
    """

    values = np.asarray(
        signal["values"],
        dtype=float,
    ).reshape(-1)

    time = np.asarray(
        signal["time"],
        dtype=float,
    ).reshape(-1)

    _validate_signal(
        values=values,
        time=time,
        signal_name=signal_name,
    )

    if len(values) == 0:
        return []

    sampling_rate_hz = signal.get(
        "sampling_rate_hz"
    )

    raster = signal.get("raster")
    device = signal.get("device")

    start_time = float(time[0])

    # The final usable boundary is determined by the
    # actual native timestamp rather than a nominal duration.
    final_time = float(time[-1])

    windows: list[SignalWindow] = []

    window_index = 0

    while True:

        end_time = (
            start_time
            + config.window_seconds
        )

        # ---------------------------------------------------------
        # Only create complete windows.
        #
        # We require the requested end boundary to exist within
        # the measured time range.
        # ---------------------------------------------------------

        if end_time > final_time:
            break

        # ---------------------------------------------------------
        # Half-open interval:
        #
        # [start_time, end_time)
        #
        # searchsorted(..., side="left") gives the first sample
        # at or after the boundary.
        # ---------------------------------------------------------

        start_sample = int(
            np.searchsorted(
                time,
                start_time,
                side="left",
            )
        )

        end_sample = int(
            np.searchsorted(
                time,
                end_time,
                side="left",
            )
        )

        if end_sample <= start_sample:
            break

        window_values = values[
            start_sample:end_sample
        ].copy()

        windows.append(
            SignalWindow(
                signal_name=signal_name,
                window_index=window_index,
                start_time=start_time,
                end_time=end_time,
                start_sample=start_sample,
                end_sample=end_sample,
                values=window_values,
                sampling_rate_hz=sampling_rate_hz,
                raster=raster,
                device=device,
            )
        )

        window_index += 1

        start_time += config.step_seconds

    return windows


def create_measurement_windows(
    measurement: dict[str, Any],
    config: WindowConfig,
) -> dict[str, list[SignalWindow]]:
    """
    Create behavioural windows for one Paderborn measurement.

    Behavioural signals are windowed independently using their
    native sampling rates.

    Slow contextual signals, such as the 1-Hz bearing temperature,
    are deliberately excluded from ordinary temporal windowing.

    They will later be attached as contextual state to the
    behavioural windows.
    """

    signals = measurement.get("signals")

    if not signals:
        raise ValueError(
            "Measurement does not contain any signals."
        )

    windowed_signals: dict[
        str,
        list[SignalWindow],
    ] = {}

    for signal_name, signal in signals.items():

        if signal_name in SLOW_CONTEXT_SIGNALS:
            continue

        if signal_name not in BEHAVIOURAL_SIGNALS:
            continue

        windowed_signals[signal_name] = (
            create_signal_windows(
                signal=signal,
                signal_name=signal_name,
                config=config,
            )
        )

    return windowed_signals


def extract_slow_context(
    measurement: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """
    Extract slow contextual signals without pretending they are
    high-frequency behavioural windows.

    Currently this captures the native temperature signal.

    The returned structure is intentionally simple. A later stage
    will associate this context with each behavioural window.
    """

    signals = measurement.get("signals")

    if not signals:
        raise ValueError(
            "Measurement does not contain any signals."
        )

    context: dict[
        str,
        dict[str, Any],
    ] = {}

    for signal_name in SLOW_CONTEXT_SIGNALS:

        if signal_name not in signals:
            continue

        signal = signals[signal_name]

        values = np.asarray(
            signal["values"],
            dtype=float,
        ).reshape(-1)

        time = np.asarray(
            signal["time"],
            dtype=float,
        ).reshape(-1)

        _validate_signal(
            values=values,
            time=time,
            signal_name=signal_name,
        )

        context[signal_name] = {
            "values": values,
            "time": time,
            "sampling_rate_hz": signal.get(
                "sampling_rate_hz"
            ),
            "raster": signal.get("raster"),
            "device": signal.get("device"),
        }

    return context