
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time
import serial
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from collections import deque

from preprocess import extract_features
from rep_counter import count_reps, EXERCISE_CONFIG

ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT_DIR / "models" / "best_model.joblib"

PORT = "COM7"
BAUD_RATE = 115200

SAMPLE_RATE = 50
WINDOW_SIZE = 100
STEP_SIZE = 50

REP_BUFFER_SIZE = 400
REP_CHECK_INTERVAL = 10
CONFIRMATION_SAMPLES = 15
MAX_GAP_MS = 100

SENSOR_COLUMNS = [
    "ax", "ay", "az",
    "gx", "gy", "gz"
]

COLUMNS = ["time_ms"] + SENSOR_COLUMNS

EXERCISES = [
    "bicep_curl",
    "shoulder_press",
    "lateral_raise"
]


def format_exercise(exercise):

    return exercise.replace("_", " ").title()


def main():

    print("=" * 60)
    print("LIVE AI EXERCISE RECOGNITION")
    print("=" * 60)

    saved_model = joblib.load(MODEL_PATH)

    model = saved_model["model"]

    feature_columns = saved_model["feature_columns"]

    print(f"\nLoaded model: {saved_model['model_name']}")

    classification_buffer = deque(
        maxlen=WINDOW_SIZE
    )

    rep_buffer = deque(
        maxlen=REP_BUFFER_SIZE
    )

    rep_counts = {
        exercise: 0
        for exercise in EXERCISES
    }

    current_exercise = "idle"

    last_rep_timestamp = float("-inf")

    previous_timestamp = None

    sample_count = 0

    with serial.Serial(
        PORT,
        BAUD_RATE,
        timeout=1
    ) as board:

        time.sleep(2)

        board.reset_input_buffer()

        print(f"Connected to ATOM S3R on {PORT}")

        print("Waiting for sensor data...")

        print("Press Ctrl+C to stop.\n")

        try:

            while True:

                line = board.readline().decode(
                    "utf-8",
                    errors="ignore"
                ).strip()

                values = line.split(",")

                if len(values) != 7:
                    continue

                try:
                    sample = list(map(float, values))
                except ValueError:
                    continue

                if not np.isfinite(sample).all():
                    continue

                timestamp = sample[0]

                # Reset buffers after timestamp gaps.
                if previous_timestamp is not None:

                    gap = timestamp - previous_timestamp

                    if gap <= 0 or gap > MAX_GAP_MS:

                        classification_buffer.clear()
                        rep_buffer.clear()

                        current_exercise = "idle"

                        last_rep_timestamp = float("-inf")

                        sample_count = 0

                previous_timestamp = timestamp

                classification_buffer.append(sample)

                sample_count += 1

                # Classify the current exercise.
                if (
                    len(classification_buffer) == WINDOW_SIZE
                    and sample_count % STEP_SIZE == 0
                ):

                    window = pd.DataFrame(
                        list(classification_buffer),
                        columns=COLUMNS
                    )

                    features = extract_features(window)

                    X = pd.DataFrame(
                        [features],
                        columns=feature_columns
                    )

                    prediction = model.predict(X)[0]

                    if prediction != current_exercise:

                        current_exercise = prediction

                        rep_buffer.clear()

                        if current_exercise != "idle":
                            rep_buffer.extend(
                                list(classification_buffer)[:-1]
                            )

                        print(  
                            f"\nExercise changed: "
                            f"{format_exercise(current_exercise)}"
                        )

                    print(
                        f"Exercise: "
                        f"{format_exercise(current_exercise):16s}"
                        f" | Total reps: "
                        f"{sum(rep_counts.values())}"
                    )

                # Do not count repetitions during idle.
                if current_exercise == "idle":
                    continue

                rep_buffer.append(sample)

                if len(rep_buffer) < 100:
                    continue

                if sample_count % REP_CHECK_INTERVAL != 0:
                    continue

                rep_df = pd.DataFrame(
                    list(rep_buffer),
                    columns=COLUMNS
                )

                _, peaks, _ = count_reps(
                    rep_df,
                    current_exercise
                )

                min_interval_ms = (
                    EXERCISE_CONFIG[current_exercise]
                    ["min_interval"] * 1000
                )

                for peak in peaks:

                    # Wait for additional samples to
                    # confirm the detected peak.
                    if peak >= (
                        len(rep_df) - CONFIRMATION_SAMPLES
                    ):
                        continue

                    peak_timestamp = (
                        rep_df["time_ms"].iloc[peak]
                    )

                    # Prevent counting the same peak
                    # repeatedly in overlapping buffers.
                    if (
                        peak_timestamp - last_rep_timestamp
                        < min_interval_ms
                    ):
                        continue

                    last_rep_timestamp = peak_timestamp

                    rep_counts[current_exercise] += 1

                    print(
                        f"REP DETECTED | "
                        f"{format_exercise(current_exercise)}"
                        f" | Reps: "
                        f"{rep_counts[current_exercise]}"
                    )

        except KeyboardInterrupt:

            print("\n\n" + "=" * 60)

            print("WORKOUT SUMMARY")

            print("=" * 60)

            for exercise, count in rep_counts.items():

                print(
                    f"{format_exercise(exercise):20s}"
                    f": {count} reps"
                )

            print(
                f"\nTotal repetitions: "
                f"{sum(rep_counts.values())}"
            )

            print("\nWearable disconnected.")


if __name__ == "__main__":
    main()
