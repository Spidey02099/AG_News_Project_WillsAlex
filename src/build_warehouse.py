
import os
import sqlite3
import pandas as pd

PROJECT = os.path.expanduser("~/ag_news_project")

SAMPLE_FILE = f"{PROJECT}/results/evaluation/test_sample_500.csv"
TFIDF_FILE = f"{PROJECT}/results/predictions/tfidf_logreg_predictions.csv"
ZERO_FILE = f"{PROJECT}/results/evaluation/qwen_zero_shot_predictions.csv"
FEW_FILE = f"{PROJECT}/results/evaluation/qwen_few_shot_predictions.csv"
LORA_FILE = f"{PROJECT}/results/evaluation/qwen_lora_predictions.csv"

DB_FILE = f"{PROJECT}/warehouse/ag_news_warehouse.db"

os.makedirs(f"{PROJECT}/warehouse", exist_ok=True)

# --------------------------------------------------
# Load and standardize predictions
# --------------------------------------------------

sample = pd.read_csv(SAMPLE_FILE)
tfidf = pd.read_csv(TFIDF_FILE)
zero = pd.read_csv(ZERO_FILE)
few = pd.read_csv(FEW_FILE)
lora = pd.read_csv(LORA_FILE)

# Match TF-IDF records to the same 500 test examples.
tfidf = sample[
    ["test_row_id", "category", "text"]
].merge(
    tfidf,
    left_on=["text", "category"],
    right_on=["text", "true_category"],
    how="left",
    validate="one_to_one"
)

assert len(sample) == 500
assert tfidf["predicted_category"].notna().all()
assert len(zero) == 500
assert len(few) == 500
assert len(lora) == 500

def standardize(df, model_name, prediction_column, time_column=None):
    result = pd.DataFrame({
        "article_id": df["test_row_id"],
        "actual_category": df["category"],
        "predicted_category": df[prediction_column],
    })

    if time_column:
        result["inference_seconds"] = df[time_column]
    else:
        result["inference_seconds"] = None

    result["model_name"] = model_name
    result["correct"] = (
        result["actual_category"] == result["predicted_category"]
    ).astype(int)

    return result

tfidf_std = standardize(
    tfidf, "TF-IDF + Logistic Regression", "predicted_category"
)

zero_std = standardize(
    zero, "Qwen Zero-shot", "qwen_prediction", "inference_seconds"
)

few_std = standardize(
    few, "Qwen Four-shot", "qwen_prediction", "inference_seconds"
)

lora_std = standardize(
    lora, "Qwen LoRA", "lora_prediction", "inference_seconds"
)

facts = pd.concat(
    [tfidf_std, zero_std, few_std, lora_std],
    ignore_index=True
)

assert len(facts) == 2000

# --------------------------------------------------
# Create star schema
# --------------------------------------------------

conn = sqlite3.connect(DB_FILE)
cur = conn.cursor()

cur.executescript("""
DROP TABLE IF EXISTS fact_classification;
DROP TABLE IF EXISTS dim_article;
DROP TABLE IF EXISTS dim_category;
DROP TABLE IF EXISTS dim_model;

CREATE TABLE dim_article (
    article_id INTEGER PRIMARY KEY,
    title TEXT,
    description TEXT,
    article_text TEXT,
    dataset_name TEXT NOT NULL,
    dataset_split TEXT NOT NULL
);

CREATE TABLE dim_category (
    category_id INTEGER PRIMARY KEY,
    category_name TEXT UNIQUE NOT NULL
);

CREATE TABLE dim_model (
    model_id INTEGER PRIMARY KEY,
    model_name TEXT UNIQUE NOT NULL,
    model_type TEXT NOT NULL,
    prompting_strategy TEXT
);

CREATE TABLE fact_classification (
    classification_id INTEGER PRIMARY KEY AUTOINCREMENT,
    article_id INTEGER NOT NULL,
    actual_category_id INTEGER NOT NULL,
    predicted_category_id INTEGER,
    model_id INTEGER NOT NULL,
    correct INTEGER NOT NULL,
    inference_seconds REAL,
    FOREIGN KEY (article_id) REFERENCES dim_article(article_id),
    FOREIGN KEY (actual_category_id) REFERENCES dim_category(category_id),
    FOREIGN KEY (predicted_category_id) REFERENCES dim_category(category_id),
    FOREIGN KEY (model_id) REFERENCES dim_model(model_id)
);
""")

# --------------------------------------------------
# Populate dimension tables
# --------------------------------------------------

articles = sample[
    ["test_row_id", "title", "description", "text"]
].drop_duplicates("test_row_id")

article_records = [
    (
        int(row.test_row_id),
        row.title,
        row.description,
        row.text,
        "AG News",
        "test_sample_500"
    )
    for row in articles.itertuples(index=False)
]

cur.executemany("""
INSERT INTO dim_article
(article_id, title, description, article_text, dataset_name, dataset_split)
VALUES (?, ?, ?, ?, ?, ?)
""", article_records)

categories = ["World", "Sports", "Business", "Sci/Tech"]

cur.executemany("""
INSERT INTO dim_category (category_name)
VALUES (?)
""", [(category,) for category in categories])

models = [
    ("TF-IDF + Logistic Regression", "Traditional ML", "Not applicable"),
    ("Qwen Zero-shot", "Large Language Model", "Zero-shot"),
    ("Qwen Four-shot", "Large Language Model", "Four-shot"),
    ("Qwen LoRA", "Fine-tuned Large Language Model", "LoRA fine-tuning")
]

cur.executemany("""
INSERT INTO dim_model (model_name, model_type, prompting_strategy)
VALUES (?, ?, ?)
""", models)

# --------------------------------------------------
# Populate fact table
# --------------------------------------------------

category_ids = {
    name: category_id
    for category_id, name in cur.execute(
        "SELECT category_id, category_name FROM dim_category"
    ).fetchall()
}

model_ids = {
    name: model_id
    for model_id, name in cur.execute(
        "SELECT model_id, model_name FROM dim_model"
    ).fetchall()
}

fact_records = []

for row in facts.itertuples(index=False):
    predicted_id = category_ids.get(row.predicted_category)

    fact_records.append((
        int(row.article_id),
        category_ids[row.actual_category],
        predicted_id,
        model_ids[row.model_name],
        int(row.correct),
        (
            float(row.inference_seconds)
            if pd.notna(row.inference_seconds)
            else None
        )
    ))

cur.executemany("""
INSERT INTO fact_classification
(article_id, actual_category_id, predicted_category_id,
 model_id, correct, inference_seconds)
VALUES (?, ?, ?, ?, ?, ?)
""", fact_records)

conn.commit()

# --------------------------------------------------
# Verify warehouse
# --------------------------------------------------

print("\nWAREHOUSE CREATED")
print("Database:", DB_FILE)

for table in [
    "dim_article",
    "dim_category",
    "dim_model",
    "fact_classification"
]:
    count = cur.execute(
        f"SELECT COUNT(*) FROM {table}"
    ).fetchone()[0]

    print(f"{table}: {count} records")

print("\nMODEL PERFORMANCE")

query = """
SELECT
    m.model_name,
    COUNT(*) AS total_predictions,
    ROUND(AVG(f.correct) * 100, 2) AS accuracy_percent,
    ROUND(AVG(f.inference_seconds), 4) AS avg_inference_seconds
FROM fact_classification f
JOIN dim_model m ON f.model_id = m.model_id
GROUP BY m.model_name
ORDER BY accuracy_percent DESC;
"""

for row in cur.execute(query):
    print(row)

conn.close()

print("\nETL completed successfully.")

