
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


RESULTS_PATH = Path("reports/results.csv")
FIGURES_DIR = Path("reports/figures")

METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc"
]


# PART A: Load evaluation results
def load_results():

    if not RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"Results file not found: {RESULTS_PATH}"
        )

    df = pd.read_csv(RESULTS_PATH)

    required_columns = ["model"] + METRICS + ["tn", "fp", "fn", "tp"]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    return df.set_index("model")


# PART B: Create comparison chart
def plot_model_comparison(df):

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    ax = df[METRICS].plot(
        kind="bar",
        figsize=(12, 6),
        width=0.8
    )

    ax.set_title("FraudLens - Model Performance Comparison")
    ax.set_xlabel("Machine Learning Models")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=15)
    ax.legend(title="Evaluation Metrics")

    plt.tight_layout()

    save_path = FIGURES_DIR / "model_comparison.png"

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nComparison chart saved: {save_path}")


# PART C: Find best model for each metric
def print_best_per_metric(df):

    print("\n===== BEST MODEL PER METRIC =====")

    for metric in METRICS:

        best_model = df[metric].idxmax()
        best_score = df.loc[best_model, metric]

        print(f"{metric.upper()}: {best_model} ({best_score:.3f})")


# PART D: Find overall best model using F1
def print_overall_best(df):

    best_model = df["f1"].idxmax()
    best = df.loc[best_model]

    print("\n===== OVERALL BEST MODEL =====")
    print(f"Model: {best_model}")
    print(f"F1-score: {best['f1']:.3f}")
    print(f"Precision: {best['precision']:.3f}")
    print(f"Recall: {best['recall']:.3f}")
    print(f"Accuracy: {best['accuracy']:.3f}")
    print(f"False Positives: {int(best['fp'])}")
    print(f"False Negatives: {int(best['fn'])}")


# MAIN PROGRAM
if __name__ == "__main__":

    results = load_results()

    print("\n===== MODEL COMPARISON =====")
    print(results[METRICS])

    plot_model_comparison(results)

    print_best_per_metric(results)

    print_overall_best(results)
