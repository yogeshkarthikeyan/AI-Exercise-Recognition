# AI Exercise Recognition Wearable

An AI-powered wearable fitness tracking system that uses motion sensors, machine learning, and digital signal processing to automatically recognize exercises, count repetitions, and monitor workouts in real time.

## Features

- Real-time exercise recognition using a Support Vector Machine (SVM).
- Automatic repetition counting for bicep curls, shoulder presses, and lateral raises.
- Idle activity detection.
- Live accelerometer and gyroscope graphs.
- Workout duration, repetition counts, and sampling rate monitoring.
- Desktop dashboard with start, stop, and reset controls.
- Automatic workout history storage in CSV format.

## Hardware and Software

**Hardware:** M5Stack ATOMS3R M-12, built-in accelerometer and gyroscope, wrist strap, USB cable, and computer.

**Software:** Arduino IDE, M5Unified, Python, PySerial, NumPy, Pandas, Scikit-learn, SciPy, Matplotlib, Joblib, and CustomTkinter.

The wearable communicates with the computer through USB serial at 115200 baud, targeting a sampling rate of 50 Hz. Wireless communication is a potential future improvement.

## System Architecture

```text
Wearable IMU -> USB Serial -> Python Data Processing
                                   |
                          Feature Extraction
                                   |
                          SVM Classification
                                   |
                          Repetition Counting
                                   |
                          Fitness Dashboard
                                   |
                            Workout History
```

## Project Structure

```text
AI-Exercise-Recognition/
├── data/                     # Raw sensor recordings
├── firmware/                 # Firmware directory
├── models/
│   └── best_model.joblib      # Trained classification model
├── results/                  # Experimental results and workout history
├── src/
│   ├── serial_reader.py
│   ├── collect_data.py
│   ├── inspect_data.py
│   ├── preprocess.py
│   ├── train_model.py
│   ├── analyze_motion.py
│   ├── rep_counter.py
│   ├── live_recognition.py
│   ├── recognition_engine.py
│   ├── workout_history.py
│   └── dashboard.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Open the project in VS Code

Open PowerShell and navigate to the project directory. For the original development computer:

```powershell
cd "C:\Users\Yogesh\Desktop\Computer Science\Python\AI-Exercise-Recognition"
```

Adjust the path if the project is stored elsewhere.

### 2. Create a virtual environment (first-time setup only)

```powershell
python -m venv .venv
```

### 3. Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies (first-time setup only)

```powershell
python -m pip install -r requirements.txt
```

If the requirements file is unavailable:

```powershell
python -m pip install pyserial numpy pandas scikit-learn scipy matplotlib joblib customtkinter
```

### 5. Set thread limits

Run these commands in each new PowerShell terminal to avoid the memory allocation issues encountered during development:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
```

### 6. Connect the wearable

Connect the ATOMS3R M-12 using USB. If the IMU streaming firmware is not already installed, open `exercise_imu_streamer.ino` in Arduino IDE, install M5Unified, select the appropriate board and port, and upload the sketch. The original development sketch was stored in the Arduino sketches directory; its presence in `firmware/` is not confirmed.

The Python serial scripts were configured for `COM7`. Check Windows Device Manager and update the port in the relevant scripts if necessary. Close Arduino Serial Monitor before running any Python program that accesses the device.

## Running the Project

Run the following commands from the project root with the virtual environment activated.

### 1. Test serial communication

```powershell
python src/serial_reader.py
```

Displays live timestamped accelerometer and gyroscope readings. Press Ctrl+C to stop.

### 2. Collect exercise data (optional)

```powershell
python src/collect_data.py --exercise bicep_curl --duration 20
python src/collect_data.py --exercise shoulder_press --duration 20
python src/collect_data.py --exercise lateral_raise --duration 20
python src/collect_data.py --exercise idle --duration 20
```

Each command records a separate labeled session. The original dataset contains six sessions per class. Keep sensor orientation consistent and avoid tension on the USB cable. New recordings will change subsequent experimental results.

### 3. Inspect the dataset

```powershell
python src/inspect_data.py
```

Displays session counts, class distribution, missing values, duplicates, and timestamp information.

### 4. Preprocess the data

```powershell
python src/preprocess.py
```

Generates `results/features.csv` using continuous 100-sample windows with a 50-sample step.

### 5. Train and evaluate the models

```powershell
python src/train_model.py
```

Trains KNN, Decision Tree, Random Forest, and SVM models, compares validation performance, evaluates the selected model on held-out sessions, and saves the trained model and experimental results.

### 6. Analyze motion signals

```powershell
python src/analyze_motion.py
```

Generates motion analysis plots in `results/motion_analysis/`.

### 7. Evaluate repetition detection on recorded sessions

```powershell
python src/rep_counter.py
```

Generates `results/rep_counts.csv` and peak detection plots in `results/rep_counting/`.

### 8. Run live recognition in the terminal

```powershell
python src/live_recognition.py
```

Displays recognized exercises and repetition counts. Press Ctrl+C to stop and display the workout summary.

### 9. Launch the fitness dashboard

```powershell
python src/dashboard.py
```

Click Start Workout, perform the supported exercises, and click Stop Workout to view the summary. Completed workouts with detected repetitions are saved automatically.

### 10. View workout history

```powershell
start results/workout_history.csv
```

Alternatively, display the CSV directly in PowerShell:

```powershell
Import-Csv results/workout_history.csv | Format-Table -AutoSize
```

**Important:** Do not run the serial reader, data collector, live recognition, and dashboard simultaneously. They require exclusive access to the same serial port. Data collection and model training are not required every time the dashboard is launched if the trained model already exists.

## Quick Start (New Terminal)

For normal use with an existing virtual environment, uploaded firmware, and trained model:

```powershell
cd "C:\Users\Yogesh\Desktop\Computer Science\Python\AI-Exercise-Recognition"
.\.venv\Scripts\Activate.ps1
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python src/dashboard.py
```

## Dataset and Methodology

The original dataset consists of 24 recording sessions, each approximately 20 seconds long.

| Activity | Sessions | Sensor readings | Feature windows |
|---|---:|---:|---:|
| Bicep curl | 6 | 6,043 | 114 |
| Shoulder press | 6 | 6,042 | 114 |
| Lateral raise | 6 | 6,046 | 114 |
| Idle | 6 | 6,042 | 114 |
| **Total** | **24** | **24,173** | **456** |

Six sensor axes are processed using two-second windows with 50% overlap. Eight statistical features are extracted per axis: mean, standard deviation, minimum, maximum, range, RMS, energy, and median. Each window contains 48 features. Timestamp discontinuities are excluded from individual windows.

The dataset was split by recording session to prevent overlapping windows from leaking between training, validation, and testing sets. The initial split contained 304 training, 76 validation, and 76 test windows. The selected model was retrained on training and validation data before final testing.

Repetition counting uses Gaussian smoothing and exercise-specific peak detection on the `ay` axis for bicep curls, `az` for shoulder presses, and `gy` for lateral raises.

## Experimental Results

### Model comparison (validation)

| Model | Accuracy | Macro F1 | Average inference latency |
|---|---:|---:|---:|
| KNN | 100.00% | 1.0000 | 1.031 ms |
| Decision Tree | 80.26% | 0.7662 | 0.603 ms |
| Random Forest | 92.11% | 0.9190 | 6.521 ms |
| SVM | 100.00% | 1.0000 | 0.895 ms |

SVM was selected based on validation performance and inference speed.

### Final held-out test results

| Metric | Result |
|---|---:|
| Accuracy | 98.68% |
| Correct predictions | 75 / 76 |
| Macro precision | 98.75% |
| Macro recall | 98.68% |
| Macro F1 | 98.68% |
| Average model inference latency | 0.839 ms |

### Preliminary live repetition counting

| Exercise | Planned repetitions | Initial trial | Updated trial |
|---|---:|---:|---:|
| Bicep curl | 10 | 9 | 10 |
| Shoulder press | 10 | 9 | 11 |
| Lateral raise | 10 | 9 | 10 |
| Total | 30 | 27 | 31 |

The absolute count error relative to planned repetitions decreased from 10% to 3.33% across these two trials. These are preliminary count comparisons, not independently verified repetition-event accuracy.

## Generated Results

- `results/features.csv`
- `results/model_comparison.csv`
- `results/test_metrics.csv`
- `results/test_predictions.csv`
- `results/confusion_matrix.png`
- `results/model_comparison.png`
- `results/motion_analysis/`
- `results/rep_counts.csv`
- `results/rep_counting/`
- `results/workout_history.csv`
- `models/best_model.joblib`

## Limitations and Future Work

The dataset was collected from a single participant, so generalization to other users has not been established. The system supports three exercises and idle activity, and repetition counting may be affected by sensor orientation, exercise speed, and movement amplitude. Model inference latency does not include the delay introduced by the two-second classification window. The wired prototype also limits mobility.

Future improvements include wireless connectivity, multi-participant data collection, additional exercises, adaptive repetition thresholds, exercise form analysis, and historical fitness progress visualizations.

## Author

Yogesh Siva Karthikeyan — University of Georgia, Fall 2026.
