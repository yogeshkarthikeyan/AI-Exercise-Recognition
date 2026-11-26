
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

ROOT_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = ROOT_DIR / "results"
MODELS_DIR = ROOT_DIR / "models"

FEATURES_FILE = RESULTS_DIR / "features.csv"

RANDOM_STATE = 42

METADATA_COLUMNS = [
    "label",
    "session_id",
    "start_time_ms"
]


def split_dataset(df):

    rng = np.random.default_rng(RANDOM_STATE)

    train_sessions = []
    val_sessions = []
    test_sessions = []

    for label in sorted(df["label"].unique()):

        sessions = (
            df[df["label"] == label]["session_id"]
            .unique()
            .to_numpy()
            .copy()
        )

        if len(sessions) != 6:
            raise ValueError(
                f"Expected 6 sessions for {label}"
            )

        rng.shuffle(sessions)

        train_sessions.extend(sessions[:4])
        val_sessions.extend(sessions[4:5])
        test_sessions.extend(sessions[5:])

    assert not (
        set(train_sessions) & set(val_sessions)
    )

    assert not (
        set(train_sessions) & set(test_sessions)
    )

    assert not (
        set(val_sessions) & set(test_sessions)
    )

    train = df[
        df["session_id"].isin(train_sessions)
    ]

    val = df[
        df["session_id"].isin(val_sessions)
    ]

    test = df[
        df["session_id"].isin(test_sessions)
    ]

    return train, val, test


def create_models():

    return {

        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(
                n_neighbors=5
            ))
        ]),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=8,
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=1
        ),

        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(
                kernel="rbf",
                C=10,
                gamma="scale",
                random_state=RANDOM_STATE
            ))
        ])
    }


def evaluate_model(model, X, y):

    predictions = model.predict(X)

    return {
        "accuracy": accuracy_score(y, predictions),

        "precision": precision_score(
            y, predictions,
            average="macro",
            zero_division=0
        ),

        "recall": recall_score(
            y, predictions,
            average="macro",
            zero_division=0
        ),

        "f1": f1_score(
            y, predictions,
            average="macro",
            zero_division=0
        )
    }


def measure_inference(model, X):

    sample = X.iloc[[0]]

    # Warm up the model.
    model.predict(sample)

    times = []

    for _ in range(100):

        start = time.perf_counter()

        model.predict(sample)

        elapsed = time.perf_counter() - start

        times.append(elapsed * 1000)

    return float(np.mean(times))


def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(FEATURES_FILE)

    feature_columns = [
        col for col in df.columns
        if col not in METADATA_COLUMNS
    ]

    train, val, test = split_dataset(df)

    X_train = train[feature_columns]
    y_train = train["label"]

    X_val = val[feature_columns]
    y_val = val["label"]

    X_test = test[feature_columns]
    y_test = test["label"]

    print("=" * 60)
    print("EXERCISE RECOGNITION MODEL TRAINING")
    print("=" * 60)

    print(f"\nTotal windows: {len(df)}")
    print(f"Features: {len(feature_columns)}")

    print(f"\nTraining windows: {len(train)}")
    print(f"Validation windows: {len(val)}")
    print(f"Testing windows: {len(test)}")

    print("\nTraining sessions:",
          train["session_id"].nunique())

    print("Validation sessions:",
          val["session_id"].nunique())

    print("Testing sessions:",
          test["session_id"].nunique())

    models = create_models()

    results = []

    for name, model in models.items():

        print(f"\nTraining {name}...")

        start = time.perf_counter()

        model.fit(X_train, y_train)

        training_time = time.perf_counter() - start

        metrics = evaluate_model(
            model, X_val, y_val
        )

        inference_time = measure_inference(
            model, X_val
        )

        results.append({
            "model": name,
            "validation_accuracy": metrics["accuracy"],
            "validation_precision": metrics["precision"],
            "validation_recall": metrics["recall"],
            "validation_f1": metrics["f1"],
            "training_time_s": training_time,
            "inference_time_ms": inference_time
        })

        print(
            f"Validation accuracy: "
            f"{metrics['accuracy']:.2%}"
        )

        print(
            f"Validation F1: "
            f"{metrics['f1']:.4f}"
        )

        print(
            f"Inference time: "
            f"{inference_time:.3f} ms"
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by=[
            "validation_f1",
            "validation_accuracy",
            "inference_time_ms"
        ],
        ascending=[False, False, True]
    )

    results_df.to_csv(
        RESULTS_DIR / "model_comparison.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    print(results_df.to_string(index=False))

    best_name = results_df.iloc[0]["model"]

    best_model = models[best_name]

    print(f"\nSelected model: {best_name}")

    # Retrain using training and validation data.
    X_final = pd.concat(
        [X_train, X_val],
        ignore_index=True
    )

    y_final = pd.concat(
        [y_train, y_val],
        ignore_index=True
    )

    best_model.fit(X_final, y_final)

    # Evaluate the selected model on unseen sessions.
    test_predictions = best_model.predict(X_test)

    test_metrics = evaluate_model(
        best_model, X_test, y_test
    )

    inference_time = measure_inference(
        best_model, X_test
    )

    print("\n" + "=" * 60)
    print("FINAL TEST RESULTS")
    print("=" * 60)

    print(f"\nBest model: {best_name}")

    print(
        f"Test accuracy: "
        f"{test_metrics['accuracy']:.2%}"
    )

    print(
        f"Test precision: "
        f"{test_metrics['precision']:.4f}"
    )

    print(
        f"Test recall: "
        f"{test_metrics['recall']:.4f}"
    )

    print(
        f"Test F1-score: "
        f"{test_metrics['f1']:.4f}"
    )

    print(
        f"Inference time: "
        f"{inference_time:.3f} ms"
    )

    print("\nClassification report:")

    print(classification_report(
        y_test,
        test_predictions,
        zero_division=0
    ))

    # Save final test metrics.
    pd.DataFrame([{
        "model": best_name,
        **test_metrics,
        "inference_time_ms": inference_time
    }]).to_csv(
        RESULTS_DIR / "test_metrics.csv",
        index=False
    )

    # Save predictions.
    predictions_df = test[
        METADATA_COLUMNS
    ].copy()

    predictions_df["predicted_label"] = (
        test_predictions
    )

    predictions_df.to_csv(
        RESULTS_DIR / "test_predictions.csv",
        index=False
    )

    # Generate confusion matrix.
    fig, ax = plt.subplots(figsize=(8, 6))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        test_predictions,
        cmap="Blues",
        xticks_rotation=30,
        ax=ax
    )

    ax.set_title(
        f"Exercise Recognition - {best_name}"
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "confusion_matrix.png",
        dpi=200
    )

    plt.close(fig)

    # Generate model comparison chart.
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        results_df["model"],
        results_df["validation_accuracy"] * 100
    )

    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_title("Machine Learning Model Comparison")
    ax.set_ylim(0, 105)

    for i, accuracy in enumerate(
        results_df["validation_accuracy"]
    ):

        ax.text(
            i,
            accuracy * 100 + 1,
            f"{accuracy:.1%}",
            ha="center"
        )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "model_comparison.png",
        dpi=200
    )

    plt.close(fig)

    # Save the trained model and feature information.
    model_path = MODELS_DIR / "best_model.joblib"

    joblib.dump({
        "model": best_model,
        "model_name": best_name,
        "feature_columns": feature_columns,
        "window_size": 100,
        "step_size": 50,
        "classes": best_model.classes_.tolist()
    }, model_path)

    print(f"\nModel saved to: {model_path}")

    print("\nModel training complete!")


if __name__ == "__main__":
    main()
