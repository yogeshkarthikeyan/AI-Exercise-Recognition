
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"

WINDOW_SIZE = 100
STEP_SIZE = 50
MAX_GAP_MS = 100

SENSOR_COLUMNS = [
    "ax", "ay", "az",
    "gx", "gy", "gz"
]

EXERCISES = [
    "bicep_curl",
    "shoulder_press",
    "lateral_raise",
    "idle"
]


def extract_features(window):

    features = {}

    for column in SENSOR_COLUMNS:

        values = window[column].to_numpy(dtype=float)

        features[f"{column}_mean"] = np.mean(values)
        features[f"{column}_std"] = np.std(values)
        features[f"{column}_min"] = np.min(values)
        features[f"{column}_max"] = np.max(values)
        features[f"{column}_range"] = np.ptp(values)
        features[f"{column}_rms"] = np.sqrt(
            np.mean(values ** 2)
        )
        features[f"{column}_energy"] = np.sum(
            values ** 2
        )
        features[f"{column}_median"] = np.median(values)

    return features


def process_session(df):

    rows = []

    df = df.reset_index(drop=True)

    # Detect gaps or invalid timestamp ordering.
    time_diff = df["time_ms"].diff()

    breaks = (
        (time_diff > MAX_GAP_MS)
        | (time_diff <= 0)
    )

    segment_ids = breaks.cumsum()

    # Process each continuous segment separately.
    for _, segment in df.groupby(segment_ids):

        segment = segment.reset_index(drop=True)

        for start in range(
            0,
            len(segment) - WINDOW_SIZE + 1,
            STEP_SIZE
        ):

            end = start + WINDOW_SIZE
            window = segment.iloc[start:end]

            values = window[SENSOR_COLUMNS].to_numpy(
                dtype=float
            )

            if not np.isfinite(values).all():
                continue

            features = extract_features(window)

            features["label"] = window["label"].iloc[0]
            features["session_id"] = (
                window["session_id"].iloc[0]
            )
            features["start_time_ms"] = (
                window["time_ms"].iloc[0]
            )

            rows.append(features)

    return rows, int(breaks.sum())


def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(DATA_DIR.glob("*.csv"))

    all_features = []
    total_gaps = 0

    print("=" * 60)
    print("EXERCISE DATA PREPROCESSING")
    print("=" * 60)

    print(f"\nWindow size: {WINDOW_SIZE}")
    print(f"Step size: {STEP_SIZE}")
    print(f"Overlap: 50%")
    print(f"CSV files found: {len(files)}\n")

    for file in files:

        df = pd.read_csv(file)

        if df.empty:
            continue

        for (label, session_id), session in df.groupby(
            ["label", "session_id"]
        ):

            if label not in EXERCISES:
                continue

            features, gaps = process_session(session)

            all_features.extend(features)
            total_gaps += gaps

            print(
                f"{file.name} | "
                f"Windows: {len(features)} | "
                f"Timestamp gaps: {gaps}"
            )

    if not all_features:
        print("No valid feature windows generated.")
        return

    feature_df = pd.DataFrame(all_features)

    output_path = RESULTS_DIR / "features.csv"

    feature_df.to_csv(output_path, index=False)

    metadata = [
        "label",
        "session_id",
        "start_time_ms"
    ]

    feature_columns = [
        col for col in feature_df.columns
        if col not in metadata
    ]

    print("\n" + "=" * 60)
    print("PREPROCESSING SUMMARY")
    print("=" * 60)

    print(f"\nTotal windows: {len(feature_df)}")
    print(f"Features per window: {len(feature_columns)}")
    print(f"Timestamp gaps detected: {total_gaps}")

    print("\nWindows per exercise:")
    print(feature_df["label"].value_counts())

    print("\nSessions per exercise:")
    print(
        feature_df.groupby("label")["session_id"].nunique()
    )

    print("\nMissing values:")
    print(feature_df.isnull().sum().sum())

    print("\nFirst five feature rows:")
    print(feature_df.head())

    print(f"\nSaved features to: {output_path}")
    print("Preprocessing complete!")


if __name__ == "__main__":
    main()
