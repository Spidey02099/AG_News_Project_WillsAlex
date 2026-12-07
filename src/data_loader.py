from pathlib import Path
from collections import Counter

import pandas as pd
from datasets import load_dataset

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"

LABEL_MAP = {
    1: "World",
    2: "Sports",
    3: "Business",
    4: "Sci/Tech",
}


def prepare_split(dataset_split):
    df = pd.DataFrame(dataset_split)

    # Preserve original fields and create combined classification text.
    df["text"] = (
        df["title"].fillna("").str.strip()
        + ". "
        + df["description"].fillna("").str.strip()
    ).str.strip()

    df["category"] = df["label"].map(LABEL_MAP)

    return df[
        ["label", "category", "title", "description", "text"]
    ]


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading AG News dataset...")
    dataset = load_dataset("sh0416/ag_news")

    train_df = prepare_split(dataset["train"])
    test_df = prepare_split(dataset["test"])

    print("\n=== DATASET VALIDATION ===")
    print("Training examples:", len(train_df))
    print("Testing examples:", len(test_df))

    print("\nTraining label distribution:")
    print(train_df["category"].value_counts().sort_index())

    print("\nTesting label distribution:")
    print(test_df["category"].value_counts().sort_index())

    print("\nMissing values:")
    print("Train:", train_df.isnull().sum().to_dict())
    print("Test:", test_df.isnull().sum().to_dict())

    print("\nEmpty text records:")
    print("Train:", (train_df["text"].str.len() == 0).sum())
    print("Test:", (test_df["text"].str.len() == 0).sum())

    print("\nDuplicate text records:")
    print("Train:", train_df["text"].duplicated().sum())
    print("Test:", test_df["text"].duplicated().sum())

    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print("\n=== SAVED DATASETS ===")
    print(train_path)
    print(test_path)

    print("\n=== SAMPLE RECORD ===")
    print(train_df.iloc[0].to_string())


if __name__ == "__main__":
    main()
