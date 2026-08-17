from pathlib import Path

import numpy as np
from scipy.io import loadmat


MAT_FILE = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "K001"
    / "K001"
    / "N15_M07_F10_K001_1.mat"
)


def unwrap(value):
    """Convert MATLAB/NumPy wrapper objects into readable Python values."""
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


def print_recursive(value, indent=0, max_depth=4):
    """Print nested MATLAB structures without dumping huge arrays."""
    prefix = " " * indent

    if indent // 2 >= max_depth:
        print(f"{prefix}<max depth reached>")
        return

    if isinstance(value, np.ndarray):

        if value.size == 0:
            print(f"{prefix}empty array")
            return

        if value.dtype.names:
            for index, item in enumerate(value.reshape(-1)):
                print(f"{prefix}[{index}]")
                print_recursive(item, indent + 2, max_depth)
            return

        if value.dtype == object:
            for index, item in enumerate(value.reshape(-1)):
                print(f"{prefix}[{index}]")
                print_recursive(item, indent + 2, max_depth)
            return

        if np.issubdtype(value.dtype, np.number):
            flat = value.reshape(-1)

            if flat.size <= 10:
                print(f"{prefix}{flat}")
            else:
                print(
                    f"{prefix}numeric array "
                    f"shape={value.shape}, "
                    f"first_values={flat[:5]}"
                )
            return

        print(f"{prefix}{value}")
        return

    if isinstance(value, np.generic):
        print(f"{prefix}{value.item()}")
        return

    print(f"{prefix}{value}")


def inspect_info(measurement):
    print("\n" + "=" * 80)
    print("INFO METADATA")
    print("=" * 80)

    info = measurement["Info"][0, 0]

    for field_name in info.dtype.names:
        value = unwrap(info[field_name])

        print(f"\n{field_name}:")
        print_recursive(value, indent=2)


def inspect_description(measurement):
    print("\n" + "=" * 80)
    print("DESCRIPTION METADATA")
    print("=" * 80)

    description = measurement["Description"][0, 0]

    for field_name in description.dtype.names:
        print(f"\n--- {field_name} ---")

        value = description[field_name]

        print_recursive(value, indent=2)


def inspect_x_channels(measurement):
    print("\n" + "=" * 80)
    print("X CHANNEL INFORMATION")
    print("=" * 80)

    entries = measurement["X"].reshape(-1)

    for index, entry in enumerate(entries):

        print(f"\n--- X[{index}] ---")

        for field_name in [
            "Name",
            "Type",
            "Unit",
            "Raster",
        ]:
            value = unwrap(entry[field_name])
            print(f"{field_name:15s}: {value}")

        data = entry["Data"]

        print(
            f"{'Data':15s}: "
            f"shape={data.shape}, "
            f"dtype={data.dtype}"
        )


def inspect_y_channels(measurement):
    print("\n" + "=" * 80)
    print("Y CHANNEL INFORMATION")
    print("=" * 80)

    entries = measurement["Y"].reshape(-1)

    for index, entry in enumerate(entries):

        print(f"\n--- Y[{index}] ---")

        for field_name in [
            "Name",
            "Type",
            "Unit",
            "Raster",
            "Device",
            "XIndex",
            "DownSampling",
        ]:
            value = unwrap(entry[field_name])
            print(f"{field_name:20s}: {value}")

        data = entry["Data"]

        print(
            f"{'Data':20s}: "
            f"shape={data.shape}, "
            f"dtype={data.dtype}"
        )


def main():

    print(f"Loading:\n{MAT_FILE}")

    data = loadmat(MAT_FILE)

    variable_name = "N15_M07_F10_K001_1"

    measurement = data[variable_name][0, 0]

    print("\nTop-level MATLAB variables:")

    for key in data:
        if not key.startswith("__"):
            print(f"  - {key}")

    inspect_info(measurement)

    inspect_description(measurement)

    inspect_x_channels(measurement)

    inspect_y_channels(measurement)


if __name__ == "__main__":
    main()