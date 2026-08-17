from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MANIFEST_PATH = (
    PROJECT_ROOT
    / "data"
    / "metadata"
    / "k001_manifest.csv"
)


# ---------------------------------------------------------------------
# Paderborn bearing-state mapping
# ---------------------------------------------------------------------
#
# This mapping is intentionally conservative.
#
# The official Paderborn dataset contains:
#   - 6 healthy bearings
#   - 12 artificially damaged bearings
#   - 14 naturally damaged bearings
#
# K001-K006 are healthy reference bearings.
#
# For Sprint 1.12 we only need to formally identify K001
# as the healthy reference asset.
#
# We will expand this mapping when additional bearing archives
# are introduced into UniCortex.
# ---------------------------------------------------------------------

HEALTHY_BEARINGS = {
    "K001",
    "K002",
    "K003",
    "K004",
    "K005",
    "K006",
}


def classify_bearing(
    machine_id: str,
) -> dict[str, str]:

    if machine_id in HEALTHY_BEARINGS:

        return {
            "bearing_state": "healthy",
            "damage_class": "none",
            "damage_origin": "none",
        }

    return {
        "bearing_state": "unknown",
        "damage_class": "unknown",
        "damage_origin": "unknown",
    }


def main() -> None:

    print("=" * 80)
    print(
        "UNICORTEX PADERBORN BEARING-STATE AUDIT"
    )
    print("=" * 80)

    if not MANIFEST_PATH.exists():

        raise FileNotFoundError(
            f"Manifest not found:\n"
            f"{MANIFEST_PATH}"
        )

    dataframe = pd.read_csv(
        MANIFEST_PATH
    )

    if "machine_id" not in dataframe.columns:

        raise ValueError(
            "Manifest does not contain "
            "'machine_id'."
        )

    # -------------------------------------------------------------
    # Classify every bearing appearing in the manifest
    # -------------------------------------------------------------

    classifications = dataframe[
        "machine_id"
    ].map(
        classify_bearing
    )

    classification_df = pd.DataFrame(
        classifications.tolist()
    )

    dataframe = pd.concat(
        [
            dataframe.reset_index(drop=True),
            classification_df,
        ],
        axis=1,
    )

    # -------------------------------------------------------------
    # Bearing summary
    # -------------------------------------------------------------

    bearing_summary = (
        dataframe[
            [
                "machine_id",
                "bearing_state",
                "damage_class",
                "damage_origin",
            ]
        ]
        .drop_duplicates()
        .sort_values(
            "machine_id"
        )
    )

    print(
        "\nBearing states:"
    )

    print(
        bearing_summary.to_string(
            index=False
        )
    )

    # -------------------------------------------------------------
    # Measurements per bearing
    # -------------------------------------------------------------

    measurement_counts = (
        dataframe.groupby(
            [
                "machine_id",
                "bearing_state",
            ]
        )
        .size()
        .reset_index(
            name="measurement_count"
        )
    )

    print(
        "\nMeasurements per bearing:"
    )

    print(
        measurement_counts.to_string(
            index=False
        )
    )

    # -------------------------------------------------------------
    # Operating-condition coverage
    # -------------------------------------------------------------

    print(
        "\nOperating-condition coverage:"
    )

    condition_counts = (
        dataframe.groupby(
            [
                "machine_id",
                "operating_condition",
            ]
        )
        .size()
        .reset_index(
            name="measurement_count"
        )
    )

    print(
        condition_counts.to_string(
            index=False
        )
    )

    # -------------------------------------------------------------
    # Validation
    # -------------------------------------------------------------

    unknown_bearings = sorted(
        dataframe.loc[
            dataframe[
                "bearing_state"
            ]
            == "unknown",
            "machine_id",
        ]
        .unique()
    )

    print(
        "\nValidation:"
    )

    if unknown_bearings:

        print(
            "WARNING: Unknown bearing IDs detected:"
        )

        for bearing in unknown_bearings:
            print(
                f"  - {bearing}"
            )

    else:

        print(
            "PASS: Every bearing in the current "
            "manifest has a known health-state mapping."
        )

    healthy_measurements = int(
        (
            dataframe[
                "bearing_state"
            ]
            == "healthy"
        ).sum()
    )

    print(
        f"\nHealthy manifest records: "
        f"{healthy_measurements}"
    )

    # -------------------------------------------------------------
    # Output
    # -------------------------------------------------------------

    output_path = (
        PROJECT_ROOT
        / "data"
        / "metadata"
        / "k001_bearing_state_audit.csv"
    )

    bearing_summary.to_csv(
        output_path,
        index=False,
    )

    print(
        "\nOutput:"
    )

    print(
        output_path
    )

    print(
        "\n" + "=" * 80
    )

    print(
        "BEARING-STATE AUDIT COMPLETE"
    )

    print(
        "=" * 80
    )


if __name__ == "__main__":
    main()