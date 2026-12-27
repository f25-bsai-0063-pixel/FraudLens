
"""
evaluate.py - Evaluate all four FraudLens models.

Run from the project root:
    python -m src.evaluate
"""

import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from src.preprocess import get_train_test_data
from src.models import train_all_models


FIG_DIR = os.path.join("reports", "figures")
RESULTS_PATH = os.path.join("reports", "results.csv")


# PART A: Calculate six evaluation metrics
def get_metrics(y_true, y_pred, y_score):

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
        "pr_auc": average_precision_score(y_true, y_score)
    }


# PART B: Plot confusion matrix
def plot_confusion_matrix(matrix, name):

    plt.figure(figsize=(4.5, 4))
    plt.imshow(matrix, cmap="Blues")
    plt.title(f"Confusion Matrix - {name}")

    plt.xticks([0, 1], ["Legitimate", "Fraud"])
    plt.yticks([0, 1], ["Legitimate", "Fraud"])

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    for row in range(2):
        for col in range(2):
            colour = (
                "white"
                if matrix[row, col] > matrix.max() / 2
                else "black"
            )

            plt.text(
                col, row, matrix[row, col],
                ha="center", va="center",
                color=colour
            )

    plt.tight_layout()

    os.makedirs(FIG_DIR, exist_ok=True)

    file_name = (
        name.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
    )

    plt.savefig(
        os.path.join(FIG_DIR, f"confusion_{file_name}.png"),
        dpi=120
    )

    plt.close()


# PART C: Evaluate one model
def evaluate_model(model, X_test, y_test, name):

    y_pred = model.predict(X_test)

    # Probability of fraud (class 1)
    y_score = model.predict_proba(X_test)[:, 1]

    matrix = confusion_matrix(y_test, y_pred)

    tn, fp, fn, tp = matrix.ravel()

    print(f"\n===== {name} =====")
    print(f"TN={tn} FP={fp} FN={fn} TP={tp}")

    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["Legitimate", "Fraud"],
            digits=3,
            zero_division=0
        )
    )

    plot_confusion_matrix(matrix, name)

    result = get_metrics(y_test, y_pred, y_score)

    result.update({
        "model": name,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    })

    return result


# PART D: Save results in CSV
def save_results(results):

    columns = [
        "model", "accuracy", "precision", "recall", "f1",
        "roc_auc", "pr_auc", "tn", "fp", "fn", "tp"
    ]

    table = pd.DataFrame(results)[columns]

    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)

    table.to_csv(RESULTS_PATH, index=False)

    return table


# MAIN PROGRAM
if __name__ == "__main__":

    X_train, X_test, y_train, y_test = get_train_test_data()

    # Train all four models
    models = train_all_models(X_train, y_train)

    results = []

    # Evaluate each model
    for name, model in models.items():

        results.append(
            evaluate_model(model, X_test, y_test, name)
        )

    # Save final results
    table = save_results(results)

    print("\nSummary of all four models:")
    print(table.round(3).to_string(index=False))

    print("\nSaved:", RESULTS_PATH)
