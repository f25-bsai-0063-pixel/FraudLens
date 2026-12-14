
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Read model evaluation results
df = pd.read_csv("reports/results.csv")

# Convert model names into shorter labels
models = df["model"]

# Create two comparison panels
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Panel 1: Accuracy
axes[0].bar(models, df["accuracy"] * 100)
axes[0].set_title("Model Accuracy Comparison")
axes[0].set_ylabel("Accuracy (%)")
axes[0].set_ylim(95, 100.1)
axes[0].tick_params(axis="x", rotation=15)

# Panel 2: Precision, Recall and F1
metrics = ["precision", "recall", "f1"]

df.set_index("model")[metrics].plot(
    kind="bar",
    ax=axes[1]
)

axes[1].set_title("Precision, Recall and F1 Comparison")
axes[1].set_ylabel("Score")
axes[1].set_ylim(0, 1)
axes[1].tick_params(axis="x", rotation=15)
axes[1].legend(["Precision", "Recall", "F1-score"])

# Overall chart title
fig.suptitle("FraudLens - Model Performance Comparison",
             fontsize=16)

plt.tight_layout()

# Save chart
plt.savefig("reports/figures/model_comparison.png",
            dpi=300,
            bbox_inches="tight")

plt.close()

print("Model comparison chart saved successfully!")
