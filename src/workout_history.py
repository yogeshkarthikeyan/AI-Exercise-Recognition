
import csv

from pathlib import Path
from datetime import datetime

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"

HISTORY_FILE = RESULTS_DIR / "workout_history.csv"

FIELDNAMES = [
    "date",
    "time",
    "duration_seconds",
    "bicep_curl",
    "shoulder_press",
    "lateral_raise",
    "total_reps"
]


def save_workout(rep_counts, duration_seconds):

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    now = datetime.now()

    workout = {
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "duration_seconds": round(duration_seconds, 2),
        "bicep_curl": rep_counts.get("bicep_curl", 0),
        "shoulder_press": rep_counts.get("shoulder_press", 0),
        "lateral_raise": rep_counts.get("lateral_raise", 0),
        "total_reps": sum(rep_counts.values())
    }

    write_header = (
        not HISTORY_FILE.exists()
        or HISTORY_FILE.stat().st_size == 0
    )

    with open(
        HISTORY_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES
        )

        if write_header:
            writer.writeheader()

        writer.writerow(workout)

    print("\nWorkout saved successfully!")
    print(f"Total repetitions: {workout['total_reps']}")
    print(f"Duration: {duration_seconds:.2f} seconds")
    print(f"Saved to: {HISTORY_FILE}")

    return workout
