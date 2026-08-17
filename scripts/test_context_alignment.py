from pathlib import Path

import numpy as np

from src.data.paderborn_loader import (
    load_paderborn_measurement,
)

from src.preprocessing.context import (
    align_temperature_to_windows,
)

from src.preprocessing.windowing import (
    WindowConfig,
    create_measurement_windows,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MAT_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "K001"
    / "K001"
    / "N15_M07_F10_K001_1.mat"
)


def main():

    print("=" * 75)
    print("UNICORTEX THERMAL CONTEXT ALIGNMENT TEST")
    print("=" * 75)

    # ---------------------------------------------------------
    # Load measurement
    # ---------------------------------------------------------

    measurement = (
        load_paderborn_measurement(
            MAT_FILE
        )
    )

    metadata = measurement["metadata"]

    print("\nMeasurement:")
    print(
        f"  Machine: "
        f"{metadata['machine_id']}"
    )
    print(
        f"  Measurement ID: "
        f"{metadata['measurement_id']}"
    )
    print(
        f"  Operating condition: "
        f"{metadata['operating_condition']}"
    )

    # ---------------------------------------------------------
    # Create behavioural windows
    # ---------------------------------------------------------

    config = WindowConfig(
        window_seconds=1.0,
        step_seconds=0.5,
    )

    windowed = create_measurement_windows(
        measurement,
        config,
    )

    vibration_windows = windowed[
        "vibration_1"
    ]

    # ---------------------------------------------------------
    # Get native temperature signal
    # ---------------------------------------------------------

    temperature = measurement[
        "signals"
    ]["temp_2_bearing_module"]

    print("\nNative temperature signal:")

    print(
        f"  Samples: "
        f"{len(temperature['values'])}"
    )

    print(
        f"  Sampling rate: "
        f"{temperature['sampling_rate_hz']:.6f} Hz"
    )

    print(
        f"  Time range: "
        f"{temperature['time'][0]:.6f}s → "
        f"{temperature['time'][-1]:.6f}s"
    )

    print("\nNative temperature observations:")

    for index, (
        timestamp,
        value,
    ) in enumerate(
        zip(
            temperature["time"],
            temperature["values"],
        )
    ):

        print(
            f"  [{index}] "
            f"time={timestamp:.6f}s | "
            f"temperature={value:.6f}"
        )

    # ---------------------------------------------------------
    # Align temperature to behavioural windows
    # ---------------------------------------------------------

    aligned = align_temperature_to_windows(
        windows=vibration_windows,
        temperature_signal=temperature,
    )

    print("\nTemperature → behavioural-window alignment:")

    for record in aligned:

        print(
            f"  Window "
            f"{record['window_index']}: "
            f"{record['window_start_time']:.3f}s → "
            f"{record['window_end_time']:.3f}s | "
            f"center="
            f"{record['window_center_time']:.3f}s | "
            f"temperature="
            f"{record['context_value']:.6f} | "
            f"source_time="
            f"{record['context_timestamp']:.6f}s | "
            f"offset="
            f"{record['context_time_offset_seconds']:.6f}s"
        )

    # ---------------------------------------------------------
    # Assertions
    # ---------------------------------------------------------

    assert len(aligned) == len(
        vibration_windows
    )

    for record in aligned:

        assert np.isfinite(
            record["context_value"]
        )

        assert np.isfinite(
            record["context_timestamp"]
        )

        assert np.isfinite(
            record["context_time_offset_seconds"]
        )

    # Temperature must remain native.
    assert len(
        temperature["values"]
    ) == 5

    # No interpolation should have been performed.
    native_temperature_values = set(
        np.asarray(
            temperature["values"]
        ).tolist()
    )

    for record in aligned:

        assert (
            record["context_value"]
            in native_temperature_values
        )

    # ---------------------------------------------------------
    # Final result
    # ---------------------------------------------------------

    print("\n" + "=" * 75)
    print(
        "THERMAL CONTEXT ALIGNMENT TEST PASSED"
    )
    print("=" * 75)


if __name__ == "__main__":
    main()