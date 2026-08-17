from pathlib import Path

from src.data.paderborn_loader import load_paderborn_measurement


MAT_FILE = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "K001"
    / "K001"
    / "N15_M07_F10_K001_1.mat"
)


def main():
    result = load_paderborn_measurement(MAT_FILE)

    print("\n" + "=" * 70)
    print("UNICORTEX PADERBORN LOADER TEST")
    print("=" * 70)

    print("\nMetadata:")
    for key, value in result["metadata"].items():
        print(f"  {key}: {value}")

    print("\nTime axes:")

    for index, axis in result["time_axes"].items():
        print(
            f"  X[{index}] | "
            f"raster={axis['raster']} | "
            f"samples={len(axis['values'])} | "
            f"sampling_rate={axis['sampling_rate_hz']:.2f} Hz"
        )

    print("\nSignals:")

    for name, signal in result["signals"].items():
        print(
            f"  {name}: "
            f"samples={len(signal['values'])}, "
            f"raster={signal['raster']}, "
            f"sampling_rate={signal['sampling_rate_hz']:.2f} Hz"
        )

    print("\nLoader test completed successfully.")


if __name__ == "__main__":
    main()