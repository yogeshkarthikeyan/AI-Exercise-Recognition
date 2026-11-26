
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path
from scipy.ndimage import gaussian_filter1d

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "results" / "motion_analysis"

EXERCISES = [
    "bicep_curl",
    "shoulder_press",
    "lateral_raise",
    "idle"
]

SENSOR_COLUMNS = [
    "ax", "ay", "az",
    "gx", "gy", "gz"
]

MAX_GAP_MS = 100


def clean_session(df):

    df = df.reset_index(drop=True)

    time_diff = df["time_ms"].diff()

    breaks = (
        (time_diff > MAX_GAP_MS)
        | (time_diff <= 0)
    )

    segment_ids = breaks.cumsum()

    segments = [
        segment
        for _, segment in df.groupby(segment_ids)
    ]

    # Keep the longest continuous recording.
    df = max(segments, key=len).copy()

    df = df.reset_index(drop=True)

    df["time_s"] = (
        df["time_ms"] - df["time_ms"].iloc[0]
    ) / 1000

    return df


def analyze_session(file, exercise):

    df = pd.read_csv(file)

    df = clean_session(df)

    t = df["time_s"].to_numpy()

    df["accel_magnitude"] = np.sqrt(
        df["ax"] ** 2
        + df["ay"] ** 2
        + df["az"] ** 2
    )

    df["gyro_magnitude"] = np.sqrt(
        df["gx"] ** 2
        + df["gy"] ** 2
        + df["gz"] ** 2
    )

    fig, axes = plt.subplots(
        4, 2,
        figsize=(15, 12),
        sharex=True
    )

    signals = SENSOR_COLUMNS + [
        "accel_magnitude",
        "gyro_magnitude"
    ]

    for ax, column in zip(axes.flat, signals):

        values = df[column].to_numpy()

        smoothed = gaussian_filter1d(
            values,
            sigma=3
        )

        ax.plot(
            t,
            values,
            alpha=0.35,
            label="Raw"
        )

        ax.plot(
            t,
            smoothed,
            linewidth=1.8,
            label="Smoothed"
        )

        ax.set_title(column)
        ax.set_xlabel("Time (seconds)")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right")

        if column.startswith("a"):
            ax.set_ylabel("Acceleration (g)")
        else:
            ax.set_ylabel("Angular velocity (deg/s)")

    fig.suptitle(
        exercise.replace("_", " ").title()
        + " - Motion Signal Analysis",
        fontsize=16
    )

    plt.tight_layout()

    output_path = (
        OUTPUT_DIR / f"{exercise}_analysis.png"
    )

    plt.savefig(output_path, dpi=150)

    plt.close(fig)

    print(f"\nExercise: {exercise}")
    print(f"Recording: {file.name}")
    print(f"Continuous samples: {len(df)}")
    print(f"Duration: {t[-1]:.2f} seconds")

    print("\nSignal statistics:")

    for column in signals:

        values = df[column].to_numpy()

        print(
            f"{column:18s} | "
            f"Min: {np.min(values):8.3f} | "
            f"Max: {np.max(values):8.3f} | "
            f"Std: {np.std(values):8.3f}"
        )

    print(f"\nSaved plot: {output_path}")


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("EXERCISE MOTION ANALYSIS")
    print("=" * 60)

    for exercise in EXERCISES:

        files = sorted(
            DATA_DIR.glob(f"{exercise}_*.csv")
        )

        if not files:
            print(f"No recordings for {exercise}")
            continue

        # Analyze the first recording of each exercise.
        analyze_session(files[0], exercise)

    print("\nMotion analysis complete!")


if __name__ == "__main__":
    main()
