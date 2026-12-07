
import os
import sqlite3
import pandas as pd

PROJECT = os.path.expanduser("~/ag_news_project")
DB = f"{PROJECT}/warehouse/ag_news_warehouse.db"
OUTPUT = f"{PROJECT}/results/warehouse"

os.makedirs(OUTPUT, exist_ok=True)

conn = sqlite3.connect(DB)

queries = {
    "overall_performance": """
        SELECT
            m.model_name,
            COUNT(*) AS total_predictions,
            SUM(f.correct) AS correct_predictions,
            ROUND(AVG(f.correct) * 100, 2) AS accuracy_percent,
            ROUND(AVG(f.inference_seconds), 4) AS avg_inference_seconds
        FROM fact_classification f
        JOIN dim_model m ON f.model_id = m.model_id
        GROUP BY m.model_name
        ORDER BY accuracy_percent DESC;
    """,

    "category_performance": """
        SELECT
            m.model_name,
            c.category_name,
            COUNT(*) AS actual_articles,
            SUM(f.correct) AS correct_predictions,
            ROUND(
                100.0 * SUM(f.correct) / COUNT(*), 2
            ) AS recall_percent
        FROM fact_classification f
        JOIN dim_model m ON f.model_id = m.model_id
        JOIN dim_category c
            ON f.actual_category_id = c.category_id
        GROUP BY m.model_name, c.category_name
        ORDER BY m.model_name, c.category_name;
    """,

    "confusion_analysis": """
        SELECT
            m.model_name,
            actual.category_name AS actual_category,
            COALESCE(predicted.category_name, 'INVALID') AS predicted_category,
            COUNT(*) AS article_count
        FROM fact_classification f
        JOIN dim_model m ON f.model_id = m.model_id
        JOIN dim_category actual
            ON f.actual_category_id = actual.category_id
        LEFT JOIN dim_category predicted
            ON f.predicted_category_id = predicted.category_id
        GROUP BY
            m.model_name,
            actual.category_name,
            predicted.category_name
        ORDER BY m.model_name, article_count DESC;
    """,

    "prediction_distribution": """
        SELECT
            m.model_name,
            COALESCE(c.category_name, 'INVALID') AS predicted_category,
            COUNT(*) AS prediction_count
        FROM fact_classification f
        JOIN dim_model m ON f.model_id = m.model_id
        LEFT JOIN dim_category c
            ON f.predicted_category_id = c.category_id
        GROUP BY m.model_name, c.category_name
        ORDER BY m.model_name, prediction_count DESC;
    """,

    "category_precision_recall": """
        WITH categories AS (
            SELECT category_id, category_name
            FROM dim_category
        ),
        models AS (
            SELECT model_id, model_name
            FROM dim_model
        ),
        scores AS (
            SELECT
                m.model_name,
                c.category_name,
                SUM(CASE
                    WHEN f.actual_category_id = c.category_id
                     AND f.predicted_category_id = c.category_id
                    THEN 1 ELSE 0
                END) AS true_positives,
                SUM(CASE
                    WHEN f.predicted_category_id = c.category_id
                    THEN 1 ELSE 0
                END) AS predicted_count,
                SUM(CASE
                    WHEN f.actual_category_id = c.category_id
                    THEN 1 ELSE 0
                END) AS actual_count
            FROM models m
            CROSS JOIN categories c
            JOIN fact_classification f
                ON f.model_id = m.model_id
            GROUP BY m.model_name, c.category_name
        )
        SELECT
            model_name,
            category_name,
            ROUND(
                100.0 * true_positives / NULLIF(predicted_count, 0), 2
            ) AS precision_percent,
            ROUND(
                100.0 * true_positives / NULLIF(actual_count, 0), 2
            ) AS recall_percent
        FROM scores
        ORDER BY model_name, category_name;
    """
}

for name, query in queries.items():
    print("\n" + "=" * 75)
    print(name.upper())
    print("=" * 75)

    df = pd.read_sql_query(query, conn)

    print(df.to_string(index=False))

    output_file = f"{OUTPUT}/{name}.csv"
    df.to_csv(output_file, index=False)

    print("\nSaved:", output_file)

conn.close()

print("\nAll OLAP queries completed.")

