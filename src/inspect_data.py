
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

SENSOR_COLUMNS = [
    "ax", "ay", "az",
    "gx", "gy", "gz"
]


def main():

    files = sorted(DATA_DIR.glob("*.csv"))

    if not files:
        print("No CSV files found.")
        return

    datasets = []

    print("=" * 60)
    print("EXERCISE DATASET INSPECTION")
    print("=" * 60)

    print(f"\nTotal CSV files: {len(files)}")

    for file in files:

        df = pd.read_csv(file)

        if df.empty:
            print(f"WARNING: Empty file: {file.name}")
            continue

        required = [
            "time_ms", "label", "session_id"
        ] + SENSOR_COLUMNS

        if not all(col in df.columns for col in required):
            print(f"WARNING: Invalid file: {file.name}")
            continue

        datasets.append(df)

        duration = (
            df["time_ms"].iloc[-1]
            - df["time_ms"].iloc[0]
        ) / 1000

        sampling_rate = (
            (len(df) - 1) / duration
            if duration > 0 else 0
        )

        print(
            f"{file.name} | "
            f"Samples: {len(df)} | "
            f"Duration: {duration:.2f}s | "
            f"Rate: {sampling_rate:.2f} Hz"
        )

    if not datasets:
        print("No valid datasets found.")
        return

    combined = pd.concat(datasets, ignore_index=True)

    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)

    print(f"\nTotal samples: {len(combined):,}")

    print("\nSamples per exercise:")
    print(combined["label"].value_counts())

    print("\nSessions per exercise:")
    print(
        combined.groupby("label")["session_id"].nunique()
    )

    print("\nMissing values:")
    print(combined.isnull().sum())

    print("\nDuplicate rows:")
    print(combined.duplicated().sum())

    print("\nSensor statistics:")
    print(combined[SENSOR_COLUMNS].describe())

    print("\nFirst five rows:")
    print(combined.head())

    print("\nDataset inspection complete!")


if __name__ == "__main__":
    main()
