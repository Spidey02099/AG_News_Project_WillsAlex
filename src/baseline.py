from pathlib import Path
import json
import time

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
import joblib


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = ROOT / "models"

for directory in [
    METRICS_DIR, PREDICTIONS_DIR, FIGURES_DIR, MODELS_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


def main():
    print("Loading prepared AG News data...")

    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    X_train = train["text"].fillna("")
    y_train = train["category"]

    X_test = test["text"].fillna("")
    y_test = test["category"]

    print("Training examples:", len(X_train))
    print("Testing examples:", len(X_test))

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                max_features=100000,
                min_df=2,
                sublinear_tf=True,
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                C=4.0,
                solver="lbfgs",
            ),
        ),
    ])

    print("\nTraining TF-IDF + Logistic Regression...")
    start = time.time()
    model.fit(X_train, y_train)
    training_seconds = time.time() - start

    print(f"Training time: {training_seconds:.2f} seconds")

    print("\nGenerating predictions...")
    start = time.time()
    predictions = model.predict(X_test)
    prediction_seconds = time.time() - start

    print(f"Prediction time: {prediction_seconds:.2f} seconds")

    accuracy = accuracy_score(y_test, predictions)

    precision, recall, macro_f1, _ = (
        precision_recall_fscore_support(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        )
    )

    weighted_precision, weighted_recall, weighted_f1, _ = (
        precision_recall_fscore_support(
            y_test,
            predictions,
            average="weighted",
            zero_division=0,
        )
    )

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "model": "TF-IDF + Logistic Regression",
        "training_examples": len(X_train),
        "testing_examples": len(X_test),
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1": weighted_f1,
        "training_time_seconds": training_seconds,
        "prediction_time_seconds": prediction_seconds,
        "classification_report": report,
    }

    print("\n=== BASELINE RESULTS ===")
    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Macro Precision:   {precision:.4f}")
    print(f"Macro Recall:      {recall:.4f}")
    print(f"Macro F1:          {macro_f1:.4f}")
    print(f"Weighted F1:       {weighted_f1:.4f}")

    print("\n=== CLASSIFICATION REPORT ===")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

    with open(METRICS_DIR / "tfidf_logreg.json", "w") as f:
        json.dump(metrics, f, indent=4)

    prediction_df = pd.DataFrame({
        "text": X_test,
        "true_category": y_test,
        "predicted_category": predictions,
        "correct": y_test.to_numpy() == predictions,
    })

    prediction_df.to_csv(
        PREDICTIONS_DIR / "tfidf_logreg_predictions.csv",
        index=False,
    )

    labels = sorted(y_train.unique())
    cm = confusion_matrix(y_test, predictions, labels=labels)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels,
    )

    fig, ax = plt.subplots(figsize=(8, 7))
    display.plot(ax=ax, cmap="Blues", xticks_rotation=30)
    ax.set_title("AG News: TF-IDF + Logistic Regression")
    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "tfidf_logreg_confusion_matrix.png",
        dpi=200,
    )
    plt.close(fig)

    joblib.dump(model, MODELS_DIR / "tfidf_logreg.joblib")

    print("\nSaved:")
    print(" - results/metrics/tfidf_logreg.json")
    print(" - results/predictions/tfidf_logreg_predictions.csv")
    print(" - results/figures/tfidf_logreg_confusion_matrix.png")
    print(" - models/tfidf_logreg.joblib")


if __name__ == "__main__":
    main()
