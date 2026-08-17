from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat


# ---------------------------------------------------------------------
# Paderborn filename structure
#
# Example:
# N15_M07_F10_K001_1.mat
#
# N15  -> speed condition
# M07  -> torque condition
# F10  -> radial force condition
# K001 -> machine/bearing identifier
# 1    -> file measurement index
# ---------------------------------------------------------------------

FILENAME_PATTERN = re.compile(
    r"(?P<speed>N\d+)_"
    r"(?P<torque>M\d+)_"
    r"(?P<force>F\d+)_"
    r"(?P<machine>K\d+)_"
    r"(?P<measurement>\d+)\.mat$"
)


def unwrap(value: Any) -> Any:
    """
    Unwrap common MATLAB/NumPy scalar containers.

    MATLAB structs loaded through scipy.io.loadmat often contain
    nested NumPy arrays even when the underlying value is scalar.
    """

    value = np.asarray(value)

    if value.size == 0:
        return None

    if value.size == 1:
        item = value.reshape(-1)[0]

        if isinstance(item, np.ndarray):
            return unwrap(item)

        if isinstance(item, np.generic):
            return item.item()

        return item

    return value


def parse_filename(path: Path) -> dict[str, Any]:
    """
    Extract filename-derived metadata from a Paderborn MAT filename.

    Important:
    The measurement number in the filename is NOT treated as the
    authoritative dataset measurement ID.

    It is preserved separately as `file_measurement_index`.
    """

    match = FILENAME_PATTERN.match(path.name)

    if match is None:
        raise ValueError(
            "Filename does not match expected Paderborn format: "
            f"{path.name}"
        )

    groups = match.groupdict()

    return {
        "machine_id": groups["machine"],
        "file_measurement_index": int(groups["measurement"]),
        "speed_code": groups["speed"],
        "torque_code": groups["torque"],
        "force_code": groups["force"],
        "operating_condition": (
            f"{groups['speed']}_"
            f"{groups['torque']}_"
            f"{groups['force']}"
        ),
    }


def extract_scalar(structure: Any, field_name: str) -> Any:
    """
    Extract a scalar field from a MATLAB structure.
    """

    return unwrap(structure[field_name])


def calculate_sampling_rate(
    time_axis: np.ndarray,
) -> float | None:
    """
    Estimate the empirical sampling rate from a native time axis.

    The median positive time difference is used to reduce sensitivity
    to small timestamp irregularities.
    """

    time_axis = np.asarray(time_axis).reshape(-1)

    if len(time_axis) < 2:
        return None

    differences = np.diff(time_axis)

    positive_differences = differences[differences > 0]

    if len(positive_differences) == 0:
        return None

    median_dt = np.median(positive_differences)

    if median_dt <= 0:
        return None

    return float(1.0 / median_dt)


def load_paderborn_measurement(
    mat_path: str | Path,
) -> dict[str, Any]:
    """
    Load one Paderborn MATLAB measurement.

    The loader preserves:

    - filename metadata
    - authoritative MATLAB measurement metadata
    - native time axes
    - empirical sampling rates
    - signal values
    - signal-to-time-axis relationships

    No resampling, filtering, interpolation, feature extraction,
    or normalization is performed here.
    """

    mat_path = Path(mat_path)

    if not mat_path.exists():
        raise FileNotFoundError(
            f"MAT file not found: {mat_path}"
        )

    # -----------------------------------------------------------------
    # Filename metadata
    # -----------------------------------------------------------------

    filename_metadata = parse_filename(mat_path)

    # -----------------------------------------------------------------
    # Load MATLAB file
    # -----------------------------------------------------------------

    matlab_data = loadmat(mat_path)

    variable_names = [
        key
        for key in matlab_data
        if not key.startswith("__")
    ]

    if len(variable_names) != 1:
        raise ValueError(
            "Expected exactly one measurement variable, "
            f"found: {variable_names}"
        )

    variable_name = variable_names[0]

    measurement = matlab_data[variable_name][0, 0]

    # -----------------------------------------------------------------
    # General metadata
    # -----------------------------------------------------------------

    info = measurement["Info"][0, 0]

    revision_major = extract_scalar(
        info,
        "RevisionMajor",
    )

    revision_minor = extract_scalar(
        info,
        "RevisionMinor",
    )

    # IMPORTANT:
    # This is the authoritative measurement ID stored inside
    # the MATLAB dataset.
    measurement_id = extract_scalar(
        info,
        "MeasurementID",
    )

    # -----------------------------------------------------------------
    # Time axes
    # -----------------------------------------------------------------

    x_entries = measurement["X"].reshape(-1)

    time_axes: dict[str, dict[str, Any]] = {}

    for index, entry in enumerate(x_entries):

        raster = unwrap(entry["Raster"])

        data = np.asarray(
            entry["Data"],
            dtype=float,
        ).reshape(-1)

        sampling_rate = calculate_sampling_rate(data)

        time_axes[str(index + 1)] = {
            "raster": raster,
            "values": data,
            "sampling_rate_hz": sampling_rate,
            "sample_count": len(data),
        }

    # -----------------------------------------------------------------
    # Signals
    # -----------------------------------------------------------------

    y_entries = measurement["Y"].reshape(-1)

    signals: dict[str, dict[str, Any]] = {}

    for entry in y_entries:

        name = unwrap(entry["Name"])

        if name is None:
            raise ValueError(
                f"Encountered a Y channel with no name "
                f"in {mat_path.name}"
            )

        raster = unwrap(entry["Raster"])
        device = unwrap(entry["Device"])

        x_index = int(
            unwrap(entry["XIndex"])
        )

        downsampling = int(
            unwrap(entry["DownSampling"])
        )

        values = np.asarray(
            entry["Data"],
            dtype=float,
        ).reshape(-1)

        time_axis_key = str(x_index)

        if time_axis_key not in time_axes:
            raise ValueError(
                f"Signal '{name}' references missing "
                f"X axis {x_index} in {mat_path.name}"
            )

        time_axis = time_axes[time_axis_key]

        signals[name] = {
            "values": values,
            "raster": raster,
            "device": device,
            "x_index": x_index,
            "downsampling": downsampling,
            "sampling_rate_hz": time_axis[
                "sampling_rate_hz"
            ],
            "time": time_axis["values"],
            "sample_count": len(values),
        }

    # -----------------------------------------------------------------
    # Final structured result
    # -----------------------------------------------------------------

    return {
        "source_file": str(mat_path),
        "mat_variable": variable_name,

        "metadata": {
            # Filename-derived metadata
            **filename_metadata,

            # Authoritative MATLAB metadata
            "measurement_id": int(measurement_id),

            "revision_major": int(
                revision_major
            ),

            "revision_minor": int(
                revision_minor
            ),
        },

        "time_axes": time_axes,

        "signals": signals,
    }