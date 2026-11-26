
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time
import serial
import joblib
import threading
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

WINDOW_SIZE = 100
STEP_SIZE = 50

REP_BUFFER_SIZE = 400
REP_CHECK_INTERVAL = 10
CONFIRMATION_SAMPLES = 15
MAX_GAP_MS = 100

COLUMNS = [
    "time_ms",
    "ax", "ay", "az",
    "gx", "gy", "gz"
]

EXERCISES = [
    "bicep_curl",
    "shoulder_press",
    "lateral_raise"
]


class RecognitionEngine:

    def __init__(self):

        saved_model = joblib.load(MODEL_PATH)

        self.model = saved_model["model"]
        self.feature_columns = saved_model["feature_columns"]

        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None

        self.reset()

    def reset(self):

        with self.lock:

            self.connected = False
            self.error = None

            self.current_exercise = "idle"

            self.rep_counts = {
                exercise: 0
                for exercise in EXERCISES
            }

            self.classification_buffer = deque(
                maxlen=WINDOW_SIZE
            )

            self.rep_buffer = deque(
                maxlen=REP_BUFFER_SIZE
            )

            self.graph_buffer = deque(maxlen=250)

            self.sample_count = 0
            self.sample_rate = 0.0

            self.previous_timestamp = None
            self.last_rep_timestamp = float("-inf")

    def start(self):

        if self.thread and self.thread.is_alive():
            return False

        self.reset()
        self.stop_event.clear()

        self.thread = threading.Thread(
            target=self.run,
            daemon=True
        )

        self.thread.start()

        return True

    def stop(self):

        self.stop_event.set()

    def is_running(self):

        return (
            self.thread is not None
            and self.thread.is_alive()
        )

    def get_snapshot(self):

        with self.lock:

            return {
                "connected": self.connected,
                "error": self.error,
                "exercise": self.current_exercise,
                "rep_counts": self.rep_counts.copy(),
                "sample_rate": self.sample_rate,
                "graph_data": list(self.graph_buffer)
            }

    def process_sample(self, sample):

        timestamp = sample[0]

        with self.lock:

            if self.previous_timestamp is not None:

                gap = timestamp - self.previous_timestamp

                if gap <= 0 or gap > MAX_GAP_MS:

                    self.classification_buffer.clear()
                    self.rep_buffer.clear()
                    self.graph_buffer.clear()

                    self.current_exercise = "idle"

                    self.last_rep_timestamp = float("-inf")

                    self.sample_count = 0

            self.previous_timestamp = timestamp

            self.classification_buffer.append(sample)
            self.graph_buffer.append(sample)

            self.sample_count += 1

            # Calculate sensor sampling rate.
            if len(self.graph_buffer) >= 2:

                first = self.graph_buffer[0][0]
                last = self.graph_buffer[-1][0]

                duration = (last - first) / 1000

                if duration > 0:

                    self.sample_rate = (
                        len(self.graph_buffer) - 1
                    ) / duration

            # Exercise classification.
            if (
                len(self.classification_buffer) == WINDOW_SIZE
                and self.sample_count % STEP_SIZE == 0
            ):

                window = pd.DataFrame(
                    list(self.classification_buffer),
                    columns=COLUMNS
                )

                features = extract_features(window)

                X = pd.DataFrame(
                    [features],
                    columns=self.feature_columns
                )

                prediction = self.model.predict(X)[0]

                if prediction != self.current_exercise:

                    self.current_exercise = prediction

                    self.rep_buffer.clear()

                    # Preserve recent motion history.
                    if prediction != "idle":

                        self.rep_buffer.extend(
                            list(
                                self.classification_buffer
                            )[:-1]
                        )

            # Ignore idle periods.
            if self.current_exercise == "idle":
                return

            self.rep_buffer.append(sample)

            if len(self.rep_buffer) < 100:
                return

            if self.sample_count % REP_CHECK_INTERVAL != 0:
                return

            rep_df = pd.DataFrame(
                list(self.rep_buffer),
                columns=COLUMNS
            )

            _, peaks, _ = count_reps(
                rep_df,
                self.current_exercise
            )

            min_interval_ms = (
                EXERCISE_CONFIG[self.current_exercise]
                ["min_interval"] * 1000
            )

            for peak in peaks:

                if peak >= (
                    len(rep_df) - CONFIRMATION_SAMPLES
                ):
                    continue

                peak_timestamp = (
                    rep_df["time_ms"].iloc[peak]
                )

                if (
                    peak_timestamp - self.last_rep_timestamp
                    < min_interval_ms
                ):
                    continue

                self.last_rep_timestamp = peak_timestamp

                self.rep_counts[
                    self.current_exercise
                ] += 1

    def run(self):

        try:

            with serial.Serial(
                PORT,
                BAUD_RATE,
                timeout=0.2
            ) as board:

                if self.stop_event.wait(2):
                    return

                board.reset_input_buffer()

                last_valid_sample = time.monotonic()

                while not self.stop_event.is_set():

                    line = board.readline().decode(
                        "utf-8",
                        errors="ignore"
                    ).strip()

                    values = line.split(",")

                    sample = None

                    if len(values) == 7:

                        try:
                            sample = list(map(float, values))
                        except ValueError:
                            pass

                    if (
                        sample is None
                        or not np.isfinite(sample).all()
                    ):

                        if (
                            time.monotonic() - last_valid_sample
                            > 5
                        ):
                            raise RuntimeError(
                                "No valid sensor data received."
                            )

                        continue

                    last_valid_sample = time.monotonic()

                    with self.lock:
                        self.connected = True

                    self.process_sample(sample)

        except Exception as error:

            with self.lock:
                self.error = str(error)

            print(f"Recognition engine error: {error}")

        finally:

            with self.lock:

                self.connected = False
                self.current_exercise = "idle"
                self.sample_rate = 0.0
