from __future__ import annotations

from typing import Any

import numpy as np


def validate_context_signal(
    context_signal: dict[str, Any],
    signal_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Validate and return a slow contextual signal's native
    timestamps and values.
    """

    values = np.asarray(
        context_signal["values"],
        dtype=float,
    ).reshape(-1)

    time = np.asarray(
        context_signal["time"],
        dtype=float,
    ).reshape(-1)

    if len(values) != len(time):
        raise ValueError(
            f"Context signal '{signal_name}' has mismatched "
            f"value/time lengths: {len(values)} vs {len(time)}."
        )

    if len(time) == 0:
        raise ValueError(
            f"Context signal '{signal_name}' is empty."
        )

    if len(time) > 1 and np.any(np.diff(time) <= 0):
        raise ValueError(
            f"Context signal '{signal_name}' has a non-monotonic "
            "or duplicate time axis."
        )

    if not np.all(np.isfinite(values)):
        raise ValueError(
            f"Context signal '{signal_name}' contains "
            "NaN or infinite values."
        )

    return time, values


def associate_context_value(
    context_signal: dict[str, Any],
    target_time: float,
    signal_name: str,
) -> dict[str, Any]:
    """
    Associate the contextual observation nearest to a target time.

    The original native timestamp is preserved.

    No interpolation is performed.
    """

    time, values = validate_context_signal(
        context_signal=context_signal,
        signal_name=signal_name,
    )

    index = int(
        np.argmin(
            np.abs(time - target_time)
        )
    )

    return {
        "value": float(values[index]),
        "timestamp": float(time[index]),
        "source_index": index,
        "time_offset_seconds": float(
            time[index] - target_time
        ),
    }


def align_context_to_windows(
    windows: list[Any],
    context_signal: dict[str, Any],
    signal_name: str,
) -> list[dict[str, Any]]:
    """
    Associate one slow contextual signal with behavioural windows.

    The contextual observation nearest to the centre of each
    behavioural window is selected.

    Important:

    - The context signal remains at its native sampling rate.
    - No interpolation is performed.
    - The original timestamp is preserved.
    - The temporal offset is recorded so alignment is auditable.
    """

    if not windows:
        return []

    aligned_context = []

    for window in windows:

        centre_time = (
            window.start_time
            + window.end_time
        ) / 2.0

        association = associate_context_value(
            context_signal=context_signal,
            target_time=centre_time,
            signal_name=signal_name,
        )

        aligned_context.append(
            {
                "window_index": window.window_index,
                "window_start_time": window.start_time,
                "window_end_time": window.end_time,
                "window_center_time": centre_time,
                "context_signal": signal_name,
                "context_value": association["value"],
                "context_timestamp": association[
                    "timestamp"
                ],
                "context_source_index": association[
                    "source_index"
                ],
                "context_time_offset_seconds": association[
                    "time_offset_seconds"
                ],
            }
        )

    return aligned_context


def align_temperature_to_windows(
    windows: list[Any],
    temperature_signal: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Convenience wrapper for the Paderborn bearing-temperature
    context signal.
    """

    return align_context_to_windows(
        windows=windows,
        context_signal=temperature_signal,
        signal_name="temp_2_bearing_module",
    )