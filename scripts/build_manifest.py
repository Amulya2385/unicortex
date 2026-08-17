from pathlib import Path

import pandas as pd

from src.data.paderborn_loader import load_paderborn_measurement


DATA_ROOT = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "K001"
    / "K001"
)

OUTPUT_FILE = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "metadata"
    / "k001_manifest.csv"
)


def main():
    mat_files = sorted(DATA_ROOT.glob("*.mat"))

    print(f"Found {len(mat_files)} MATLAB files.")

    if not mat_files:
        raise FileNotFoundError(
            f"No .mat files found in {DATA_ROOT}"
        )

    records = []

    for index, mat_file in enumerate(mat_files, start=1):

        print(
            f"[{index}/{len(mat_files)}] "
            f"Processing {mat_file.name}"
        )

        result = load_paderborn_measurement(mat_file)

        metadata = result["metadata"]

        record = {
            "source_file": mat_file.name,
            "machine_id": metadata["machine_id"],
            "measurement_id": metadata["measurement_id"],
            "file_measurement_index": metadata[
                "file_measurement_index"
            ],
            "speed_code": metadata["speed_code"],
            "torque_code": metadata["torque_code"],
            "force_code": metadata["force_code"],
            "operating_condition": metadata[
                "operating_condition"
            ],
            "revision_major": metadata["revision_major"],
            "revision_minor": metadata["revision_minor"],
        }

        for signal_name, signal in result["signals"].items():

            record[f"{signal_name}_samples"] = len(
                signal["values"]
            )

            record[f"{signal_name}_sampling_rate_hz"] = (
                signal["sampling_rate_hz"]
            )

        records.append(record)

    manifest = pd.DataFrame(records)

    manifest = manifest.sort_values(
        [
            "operating_condition",
            "measurement_id",
        ]
    ).reset_index(drop=True)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print("\n" + "=" * 70)
    print("MANIFEST CREATED")
    print("=" * 70)

    print(f"Rows: {len(manifest)}")
    print(f"Columns: {len(manifest.columns)}")
    print(f"Output: {OUTPUT_FILE}")

    print("\nMeasurements by operating condition:")

    print(
        manifest[
            "operating_condition"
        ].value_counts().sort_index()
    )


if __name__ == "__main__":
    main()