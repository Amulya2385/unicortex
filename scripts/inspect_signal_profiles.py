from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.data.paderborn_loader import load_paderborn_measurement


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "K001"
    / "K001"
)

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "signal_profiles"
)


# One representative measurement from each operating condition.
REPRESENTATIVE_FILES = [
    "N09_M07_F10_K001_1.mat",
    "N15_M01_F10_K001_1.mat",
    "N15_M07_F04_K001_1.mat",
    "N15_M07_F10_K001_1.mat",
]


# Signals we want to inspect.
SIGNALS_TO_PLOT = [
    "vibration_1",
    "phase_current_1",
    "phase_current_2",
    "speed",
    "torque",
    "force",
    "temp_2_bearing_module",
]


def plot_signal(
    signal_name: str,
    signal: dict,
    output_path: Path,
) -> None:
    """Plot one complete native-rate signal."""

    time = np.asarray(signal["time"])
    values = np.asarray(signal["values"])

    plt.figure(figsize=(12, 5))

    plt.plot(time, values)

    plt.xlabel("Time (s)")
    plt.ylabel(signal_name)

    plt.title(
        f"{signal_name} | "
        f"{signal['raster']} | "
        f"{signal['sampling_rate_hz']:.2f} Hz"
    )

    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=150,
    )

    plt.close()


def main():

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 80)
    print("UNICORTEX SIGNAL PROFILE INSPECTION")
    print("=" * 80)

    for filename in REPRESENTATIVE_FILES:

        mat_path = DATA_ROOT / filename

        print(f"\nProcessing: {filename}")

        if not mat_path.exists():
            print(
                f"WARNING: File not found: {mat_path}"
            )
            continue

        result = load_paderborn_measurement(
            mat_path
        )

        condition = result[
            "metadata"
        ]["operating_condition"]

        output_dir = (
            OUTPUT_ROOT / condition
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        print(
            f"Operating condition: {condition}"
        )

        for signal_name in SIGNALS_TO_PLOT:

            if signal_name not in result["signals"]:
                print(
                    f"  Missing signal: {signal_name}"
                )
                continue

            signal = result["signals"][
                signal_name
            ]

            output_path = (
                output_dir
                / f"{signal_name}.png"
            )

            plot_signal(
                signal_name,
                signal,
                output_path,
            )

            print(
                f"  Saved: {output_path}"
            )

    print("\n" + "=" * 80)
    print("SIGNAL PROFILE INSPECTION COMPLETE")
    print("=" * 80)

    print(
        f"\nPlots saved under:\n{OUTPUT_ROOT}"
    )


if __name__ == "__main__":
    main()