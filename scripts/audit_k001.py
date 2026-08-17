from pathlib import Path

import numpy as np
import pandas as pd

from src.data.paderborn_loader import load_paderborn_measurement


DATA_ROOT = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "K001"
    / "K001"
)

MANIFEST_FILE = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "metadata"
    / "k001_manifest.csv"
)


EXPECTED_SIGNALS = {
    "force",
    "phase_current_1",
    "phase_current_2",
    "speed",
    "temp_2_bearing_module",
    "torque",
    "vibration_1",
}


def main():

    manifest = pd.read_csv(MANIFEST_FILE)

    print("=" * 80)
    print("UNICORTEX K001 DATA-QUALITY AUDIT")
    print("=" * 80)

    print(f"\nManifest rows: {len(manifest)}")

    # ---------------------------------------------------------
    # Containers for audit statistics
    # ---------------------------------------------------------

    missing_signal_files = []
    nan_inf_records = []
    invalid_time_axes = []

    sampling_records = []

    # ---------------------------------------------------------
    # Audit every MAT file
    # ---------------------------------------------------------

    mat_files = sorted(DATA_ROOT.glob("*.mat"))

    print(f"MAT files found: {len(mat_files)}")

    for index, mat_file in enumerate(mat_files, start=1):

        print(
            f"\rAuditing [{index}/{len(mat_files)}] "
            f"{mat_file.name}",
            end="",
            flush=True,
        )

        result = load_paderborn_measurement(mat_file)

        signals = result["signals"]
        time_axes = result["time_axes"]

        # -----------------------------------------------------
        # Signal presence
        # -----------------------------------------------------

        available_signals = set(signals.keys())

        missing = EXPECTED_SIGNALS - available_signals

        if missing:
            missing_signal_files.append(
                {
                    "file": mat_file.name,
                    "missing_signals": sorted(missing),
                }
            )

        # -----------------------------------------------------
        # NaN / Inf audit
        # -----------------------------------------------------

        for signal_name, signal in signals.items():

            values = np.asarray(signal["values"])

            nan_count = int(
                np.isnan(values).sum()
            )

            inf_count = int(
                np.isinf(values).sum()
            )

            if nan_count > 0 or inf_count > 0:

                nan_inf_records.append(
                    {
                        "file": mat_file.name,
                        "signal": signal_name,
                        "nan_count": nan_count,
                        "inf_count": inf_count,
                        "sample_count": len(values),
                    }
                )

        # -----------------------------------------------------
        # Time-axis validation
        # -----------------------------------------------------

        for axis_id, axis in time_axes.items():

            time = np.asarray(axis["values"])

            if len(time) < 2:
                continue

            differences = np.diff(time)

            non_positive = int(
                np.sum(differences <= 0)
            )

            if non_positive > 0:

                invalid_time_axes.append(
                    {
                        "file": mat_file.name,
                        "axis": axis_id,
                        "raster": axis["raster"],
                        "non_positive_differences": (
                            non_positive
                        ),
                    }
                )

        # -----------------------------------------------------
        # Sampling-rate statistics
        # -----------------------------------------------------

        for signal_name, signal in signals.items():

            sampling_records.append(
                {
                    "file": mat_file.name,
                    "signal": signal_name,
                    "raster": signal["raster"],
                    "sample_count": len(
                        signal["values"]
                    ),
                    "sampling_rate_hz": (
                        signal["sampling_rate_hz"]
                    ),
                }
            )

    print("\n")

    sampling_df = pd.DataFrame(
        sampling_records
    )

    # ---------------------------------------------------------
    # Summary
    # ---------------------------------------------------------

    print("=" * 80)
    print("AUDIT SUMMARY")
    print("=" * 80)

    print(
        f"\nFiles audited: "
        f"{len(mat_files)}"
    )

    print(
        f"Missing-signal files: "
        f"{len(missing_signal_files)}"
    )

    print(
        f"NaN/Inf records: "
        f"{len(nan_inf_records)}"
    )

    print(
        f"Invalid time-axis files: "
        f"{len(invalid_time_axes)}"
    )

    # ---------------------------------------------------------
    # Sampling statistics
    # ---------------------------------------------------------

    print("\n" + "=" * 80)
    print("SAMPLING-RATE STATISTICS")
    print("=" * 80)

    print(
        sampling_df
        .groupby(
            ["signal", "raster"]
        )["sampling_rate_hz"]
        .agg(
            [
                "count",
                "min",
                "max",
                "mean",
                "std",
            ]
        )
        .to_string()
    )

    # ---------------------------------------------------------
    # Sample-count statistics
    # ---------------------------------------------------------

    print("\n" + "=" * 80)
    print("SAMPLE-COUNT STATISTICS")
    print("=" * 80)

    print(
        sampling_df
        .groupby(
            ["signal", "raster"]
        )["sample_count"]
        .agg(
            [
                "count",
                "min",
                "max",
                "mean",
                "std",
            ]
        )
        .to_string()
    )

    # ---------------------------------------------------------
    # Detailed problems
    # ---------------------------------------------------------

    if missing_signal_files:

        print("\n" + "=" * 80)
        print("MISSING SIGNALS")
        print("=" * 80)

        for record in missing_signal_files:
            print(record)

    if nan_inf_records:

        print("\n" + "=" * 80)
        print("NAN / INF RECORDS")
        print("=" * 80)

        for record in nan_inf_records:
            print(record)

    if invalid_time_axes:

        print("\n" + "=" * 80)
        print("INVALID TIME AXES")
        print("=" * 80)

        for record in invalid_time_axes:
            print(record)

    # ---------------------------------------------------------
    # Final verdict
    # ---------------------------------------------------------

    print("\n" + "=" * 80)
    print("DATA-QUALITY VERDICT")
    print("=" * 80)

    if (
        not missing_signal_files
        and not nan_inf_records
        and not invalid_time_axes
    ):
        print(
            "\nPASS: No structural, NaN/Inf, "
            "or time-axis problems detected."
        )
    else:
        print(
            "\nREVIEW REQUIRED: "
            "One or more data-quality issues were detected."
        )


if __name__ == "__main__":
    main()