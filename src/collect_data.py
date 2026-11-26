
import serial
import time
import csv
import argparse
from pathlib import Path
from datetime import datetime

PORT = "COM7"
BAUD_RATE = 115200

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

EXERCISES = [
    "bicep_curl",
    "shoulder_press",
    "lateral_raise",
    "idle"
]


def collect_data(exercise, duration):

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    session_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    filename = DATA_DIR / f"{exercise}_{session_id}.csv"

    with serial.Serial(PORT, BAUD_RATE, timeout=1) as board:

        time.sleep(2)

        print(f"\nExercise: {exercise}")
        print(f"Duration: {duration} seconds")
        print("Get ready!")

        for i in range(5, 0, -1):
            print(i)
            time.sleep(1)

        board.reset_input_buffer()

        print("\nRecording started!")

        sample_count = 0
        start_time = time.monotonic()

        with open(filename, "w", newline="") as file:

            writer = csv.writer(file)

            writer.writerow([
                "time_ms",
                "ax", "ay", "az",
                "gx", "gy", "gz",
                "label",
                "session_id"
            ])

            try:
                while time.monotonic() - start_time < duration:

                    line = board.readline().decode(
                        "utf-8", errors="ignore"
                    ).strip()

                    values = line.split(",")

                    if len(values) != 7:
                        continue

                    try:
                        sensor_data = list(map(float, values))
                    except ValueError:
                        continue

                    writer.writerow(
                        sensor_data + [exercise, session_id]
                    )

                    sample_count += 1

                    if sample_count % 50 == 0:
                        elapsed = time.monotonic() - start_time

                        print(
                            f"Samples: {sample_count} | "
                            f"Time: {elapsed:.1f}/{duration}s"
                        )

            except KeyboardInterrupt:
                print("\nRecording stopped early.")

        elapsed = time.monotonic() - start_time

        print("\nRecording complete!")
        print(f"Total samples: {sample_count}")
        print(f"Actual duration: {elapsed:.2f} seconds")
        print(f"Sampling rate: {sample_count / elapsed:.2f} Hz")
        print(f"Saved to: {filename}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--exercise",
        required=True,
        choices=EXERCISES
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=20
    )

    args = parser.parse_args()

    if args.duration <= 0:
        parser.error("Duration must be positive.")

    collect_data(args.exercise, args.duration)
