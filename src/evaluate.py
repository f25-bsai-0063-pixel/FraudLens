
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

from src.preprocess import get_train_test_data
from src.models import train_all_models


# PART A: Calculate evaluation metrics
def get_metrics(y_true, y_pred):

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


# PART B: Plot and save confusion matrix
def plot_confusion_matrix(y_true, y_pred, model_name):

    cm = confusion_matrix(y_true, y_pred)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Legitimate", "Fraud"]
    )

    display.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()

    figures_dir = Path("reports/figures")
    figures_dir.mkdir(parents=True, exist_ok=True)

    filename = (
        model_name.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
    )

    save_path = figures_dir / f"confusion_{filename}.png"

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Confusion matrix saved: {save_path}")


# PART B: Evaluate a model
def evaluate_model(model, X_test, y_test, model_name):

    y_pred = model.predict(X_test)

    print(f"\nClassification Report - {model_name}")

    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["Legitimate", "Fraud"],
            zero_division=0
        )
    )

    plot_confusion_matrix(y_test, y_pred, model_name)

    metrics = get_metrics(y_test, y_pred)

    results = {
        "model": model_name,
        **metrics
    }

    return results


# PART C: Save results in CSV
def save_results(results):

    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(results)

    save_path = reports_dir / "results.csv"
    df.to_csv(save_path, index=False)

    print(f"\nResults saved successfully: {save_path}")
    print(df)


# MAIN PROGRAM
if __name__ == "__main__":

    # Load prepared dataset
    X_train, X_test, y_train, y_test = get_train_test_data()

    # Train all three models
    models = train_all_models(X_train, y_train)

    # Evaluate every model
    all_results = []

    for model_name, model in models.items():

        results = evaluate_model(
            model,
            X_test,
            y_test,
            model_name
        )

        all_results.append(results)

    # Save combined results
    save_results(all_results)
