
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
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
from analyze_motion import clean_session

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
PLOT_DIR = RESULTS_DIR / "rep_counting"

SAMPLE_RATE = 50
SMOOTHING_SIGMA = 3

EXERCISE_CONFIG = {

    "bicep_curl": {
        "axis": "ay",
        "direction": -1,
        "prominence": 0.65,
        "height": 0.25,
        "min_interval": 1.2
    },

    "lateral_raise": {
        "axis": "gy",
        "direction": -1,
        "prominence": 100,
        "height": 65,
        "min_interval": 1.2
    },

    "shoulder_press": {
        "axis": "az",
        "direction": 1,
        "prominence": 0.12,
        "height": 0.20,
        "min_interval": 1.5
    }
}


def count_reps(df, exercise):

    if exercise == "idle":
        return 0, np.array([], dtype=int), None

    if exercise not in EXERCISE_CONFIG:
        raise ValueError(
            f"Unknown exercise: {exercise}"
        )

    config = EXERCISE_CONFIG[exercise]

    axis = config["axis"]

    raw_signal = df[axis].to_numpy(dtype=float)

    smoothed_signal = gaussian_filter1d(
        raw_signal,
        sigma=SMOOTHING_SIGMA
    )

    detection_signal = (
        smoothed_signal * config["direction"]
    )

    min_distance = int(
        config["min_interval"] * SAMPLE_RATE
    )

    peaks, properties = find_peaks(
        detection_signal,
        height=config["height"],
        prominence=config["prominence"],
        distance=min_distance
    )

    rep_count = len(peaks)

    return rep_count, peaks, smoothed_signal


def plot_reps(
    df,
    exercise,
    rep_count,
    peaks,
    smoothed_signal,
    session_name
):

    if exercise == "idle":
        return

    config = EXERCISE_CONFIG[exercise]

    axis = config["axis"]

    t = df["time_s"].to_numpy()

    raw_signal = df[axis].to_numpy()

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        t,
        raw_signal,
        alpha=0.35,
        label="Raw signal"
    )

    ax.plot(
        t,
        smoothed_signal,
        linewidth=2,
        label="Smoothed signal"
    )

    ax.scatter(
        t[peaks],
        smoothed_signal[peaks],
        color="red",
        s=65,
        zorder=5,
        label="Detected repetitions"
    )

    for i, peak in enumerate(peaks):

        ax.annotate(
            f"Rep {i + 1}",
            (
                t[peak],
                smoothed_signal[peak]
            ),
            xytext=(0, 15),
            textcoords="offset points",
            ha="center",
            fontsize=9
        )

    exercise_name = (
        exercise.replace("_", " ").title()
    )

    ax.set_title(
        f"{exercise_name} | "
        f"Detected Reps: {rep_count}"
    )

    ax.set_xlabel("Time (seconds)")

    if axis.startswith("a"):
        ax.set_ylabel(f"{axis} (g)")
    else:
        ax.set_ylabel(f"{axis} (deg/s)")

    ax.grid(alpha=0.3)
    ax.legend()

    plt.tight_layout()

    output_path = (
        PLOT_DIR / f"{session_name}_reps.png"
    )

    plt.savefig(output_path, dpi=150)

    plt.close(fig)


def main():

    PLOT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    files = sorted(DATA_DIR.glob("*.csv"))

    results = []

    print("=" * 60)
    print("EXERCISE REPETITION COUNTING")
    print("=" * 60)

    print(f"\nRecordings found: {len(files)}")

    for file in files:

        df = pd.read_csv(file)

        if df.empty:
            continue

        exercise = df["label"].iloc[0]

        session_id = df["session_id"].iloc[0]

        df = clean_session(df)

        rep_count, peaks, signal = count_reps(
            df,
            exercise
        )

        duration = df["time_s"].iloc[-1]

        print(
            f"{file.name} | "
            f"Reps: {rep_count} | "
            f"Duration: {duration:.2f}s"
        )

        results.append({
            "exercise": exercise,
            "session_id": session_id,
            "detected_reps": rep_count,
            "duration_s": duration
        })

        plot_reps(
            df,
            exercise,
            rep_count,
            peaks,
            signal,
            file.stem
        )

    if not results:
        print("No valid recordings found.")
        return

    results_df = pd.DataFrame(results)

    output_path = RESULTS_DIR / "rep_counts.csv"

    results_df.to_csv(
        output_path,
        index=False
    )

    print("\n" + "=" * 60)
    print("REPETITION COUNTING SUMMARY")
    print("=" * 60)

    summary = results_df.groupby(
        "exercise"
    )["detected_reps"].agg([
        "count",
        "sum",
        "mean",
        "min",
        "max"
    ])

    print("\n", summary.to_string())

    print(
        f"\nTotal detected repetitions: "
        f"{results_df['detected_reps'].sum()}"
    )

    print(f"\nResults saved to: {output_path}")

    print(f"Plots saved to: {PLOT_DIR}")

    print("\nRepetition counting complete!")


if __name__ == "__main__":
    main()
