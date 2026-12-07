import os
import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

PROJECT = os.path.expanduser("~/ag_news_project")
DB = f"{PROJECT}/warehouse/ag_news_warehouse.db"
OUT = f"{PROJECT}/results/figures"

os.makedirs(OUT, exist_ok=True)

conn = sqlite3.connect(DB)

models = [
    "TF-IDF + Logistic Regression",
    "Qwen LoRA",
    "Qwen Zero-shot",
    "Qwen Four-shot"
]

categories = ["World", "Sports", "Business", "Sci/Tech"]

# --------------------------------------------------
# 1. Overall accuracy comparison
# --------------------------------------------------

performance = pd.read_sql_query("""
SELECT
    m.model_name,
    ROUND(AVG(f.correct) * 100, 2) AS accuracy
FROM fact_classification f
JOIN dim_model m ON f.model_id = m.model_id
GROUP BY m.model_name
""", conn)

performance["model_name"] = pd.Categorical(
    performance["model_name"],
    categories=models,
    ordered=True
)
performance = performance.sort_values("model_name")

plt.figure(figsize=(11, 6))
bars = plt.bar(
    performance["model_name"].astype(str),
    performance["accuracy"]
)

plt.ylabel("Accuracy (%)")
plt.title("Model Accuracy on the 500-Article Test Sample")
plt.ylim(0, 105)
plt.xticks(rotation=15, ha="right")

for bar, value in zip(bars, performance["accuracy"]):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{value:.1f}%",
        ha="center"
    )

plt.tight_layout()
plt.savefig(f"{OUT}/model_accuracy.png", dpi=300)
plt.close()

# --------------------------------------------------
# 2. Category precision, recall, and F1
# --------------------------------------------------

metrics = pd.read_sql_query("""
WITH category_scores AS (
    SELECT
        m.model_name,
        c.category_name,
        SUM(CASE
            WHEN f.actual_category_id = c.category_id
             AND f.predicted_category_id = c.category_id
            THEN 1 ELSE 0
        END) AS tp,
        SUM(CASE
            WHEN f.predicted_category_id = c.category_id
            THEN 1 ELSE 0
        END) AS predicted_count,
        SUM(CASE
            WHEN f.actual_category_id = c.category_id
            THEN 1 ELSE 0
        END) AS actual_count
    FROM fact_classification f
    JOIN dim_model m ON f.model_id = m.model_id
    CROSS JOIN dim_category c
    GROUP BY m.model_name, c.category_name
)
SELECT
    model_name,
    category_name,
    100.0 * tp / NULLIF(predicted_count, 0) AS precision,
    100.0 * tp / NULLIF(actual_count, 0) AS recall
FROM category_scores
""", conn)

metrics["f1"] = (
    2 * metrics["precision"] * metrics["recall"]
    / (metrics["precision"] + metrics["recall"])
)

fig, axes = plt.subplots(2, 2, figsize=(16, 10), sharey=True)
axes = axes.flatten()

for ax, model_name in zip(axes, models):
    subset = (
        metrics[metrics["model_name"] == model_name]
        .set_index("category_name")
        .reindex(categories)
    )

    x = np.arange(len(categories))
    width = 0.24

    ax.bar(x - width, subset["precision"], width, label="Precision")
    ax.bar(x, subset["recall"], width, label="Recall")
    ax.bar(x + width, subset["f1"], width, label="F1")

    ax.set_title(model_name)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=25, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Score (%)")
    ax.legend(fontsize=8)

fig.suptitle(
    "Category-Level Classification Performance",
    fontsize=15
)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(f"{OUT}/category_metrics.png", dpi=300)
plt.close(fig)

# --------------------------------------------------
# 3. Confusion matrices for all four models
# --------------------------------------------------


# Explicitly render and annotate all confusion matrices

matrix_categories = ["World", "Sports", "Business", "Sci/Tech"]
labels = matrix_categories + ["INVALID"]

for model_name in models:
    model_id = int(pd.read_sql_query(
        "SELECT model_id FROM dim_model WHERE model_name = ?",
        conn,
        params=(model_name,)
    ).iloc[0, 0])

    predictions = pd.read_sql_query("""
        SELECT
            actual.category_name AS actual,
            COALESCE(predicted.category_name, 'INVALID') AS predicted
        FROM fact_classification f
        JOIN dim_category actual
            ON f.actual_category_id = actual.category_id
        LEFT JOIN dim_category predicted
            ON f.predicted_category_id = predicted.category_id
        WHERE f.model_id = ?
    """, conn, params=(model_id,))

    cm = confusion_matrix(
        predictions["actual"],
        predictions["predicted"],
        labels=labels
    )

    fig, ax = plt.subplots(figsize=(9, 7))

    image = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax, label="Number of articles")

    threshold = cm.max() / 2.0

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > threshold else "black",
                fontsize=11,
                fontweight="bold"
            )

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted Category",
        ylabel="Actual Category",
        title=f"Confusion Matrix: {model_name}"
    )

    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="gray", linestyle="-", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    fig.tight_layout()

    filename = (
        model_name.lower()
        .replace(" + ", "_")
        .replace(" ", "_")
        .replace("/", "_")
    )

    fig.savefig(
        f"{OUT}/confusion_{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

    print(f"Generated {filename}: {cm.sum()} predictions")

conn.close()

print("Figures generated successfully:")
for filename in sorted(os.listdir(OUT)):
    if filename.endswith(".png"):
        print(filename)

print("\nSaved to:", OUT)
