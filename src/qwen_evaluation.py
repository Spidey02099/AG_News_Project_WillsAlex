
import os
import json
import time
import re
import random
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

from transformers import AutoTokenizer, AutoModelForCausalLM

# --------------------------------------------------
# Configuration
# --------------------------------------------------

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
PROJECT_DIR = os.path.expanduser("~/ag_news_project")

SAMPLE_PATH = os.path.join(
    PROJECT_DIR, "results/evaluation/test_sample_500.csv"
)
TRAIN_PATH = os.path.join(PROJECT_DIR, "data/train.csv")

OUTPUT_DIR = os.path.join(
    PROJECT_DIR, "results/evaluation"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

CATEGORIES = ["World", "Sports", "Business", "Sci/Tech"]
SEED = 42
MAX_NEW_TOKENS = 12

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# --------------------------------------------------
# Load data
# --------------------------------------------------

test_df = pd.read_csv(SAMPLE_PATH)
train_df = pd.read_csv(TRAIN_PATH)

print("Test sample:", len(test_df))
print("Training data:", len(train_df))
print("\nTest category distribution:")
print(test_df["category"].value_counts())

assert len(test_df) == 500
assert set(test_df["category"].unique()) == set(CATEGORIES)

# --------------------------------------------------
# Select four few-shot examples from training data
# --------------------------------------------------

few_shot_examples = []

for category in CATEGORIES:
    candidates = train_df[train_df["category"] == category]
    example = candidates.sample(n=1, random_state=SEED)

    few_shot_examples.append({
        "category": category,
        "text": example.iloc[0]["text"]
    })

print("\nFew-shot examples selected:")
for example in few_shot_examples:
    print(example["category"], ":", example["text"][:150])

# --------------------------------------------------
# Load model
# --------------------------------------------------

print("\nLoading Qwen model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True
)

model = model.to("cuda")
model.eval()

print("Model loaded.")
print("GPU memory:",
      round(torch.cuda.memory_allocated() / 1024**3, 2), "GB")

# --------------------------------------------------
# Prompt construction
# --------------------------------------------------

SYSTEM_PROMPT = (
    "You are a news classification system. "
    "Classify each news article into exactly one category: "
    "World, Sports, Business, or Sci/Tech. "
    "Return only the category name."
)

def build_messages(text, mode):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if mode == "few-shot":
        examples_text = "Here are labeled examples:\n\n"

        for example in few_shot_examples:
            examples_text += (
                f"Article: {example['text']}\n"
                f"Category: {example['category']}\n\n"
            )

        messages.append({
            "role": "user",
            "content": examples_text +
                       "Now classify this article:\n" + text
        })

    else:
        messages.append({
            "role": "user",
            "content": "Classify this article:\n" + text
        })

    return messages

# --------------------------------------------------
# Prediction parser
# --------------------------------------------------

def parse_prediction(raw_output):
    normalized = raw_output.strip().lower()

    for category in CATEGORIES:
        if normalized == category.lower():
            return category

    # Handle a category followed by punctuation or explanation.
    for category in CATEGORIES:
        pattern = r"^" + re.escape(category.lower()) + r"\b"
        if re.match(pattern, normalized):
            return category

    return "INVALID"

# --------------------------------------------------
# Run evaluation
# --------------------------------------------------

def evaluate_mode(mode):
    predictions = []
    raw_outputs = []
    inference_times = []

    print(f"\nStarting {mode} evaluation...")

    for index, row in test_df.iterrows():
        messages = build_messages(row["text"], mode)

        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to("cuda")

        start_time = time.time()

        with torch.inference_mode():
            outputs = model.generate(
                inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

        elapsed = time.time() - start_time

        generated_tokens = outputs[0][inputs.shape[1]:]
        raw = tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        ).strip()

        prediction = parse_prediction(raw)

        raw_outputs.append(raw)
        predictions.append(prediction)
        inference_times.append(elapsed)

        if (len(predictions) % 25) == 0:
            print(
                f"{len(predictions)}/{len(test_df)} completed | "
                f"Latest prediction: {prediction}"
            )

    # Invalid predictions count as incorrect.
    y_true = test_df["category"].tolist()
    y_pred = [
        p if p in CATEGORIES else "__INVALID__"
        for p in predictions
    ]

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=CATEGORIES,
        average="macro",
        zero_division=0
    )

    accuracy = accuracy_score(y_true, y_pred)

    results = {
        "model": MODEL_ID,
        "mode": mode,
        "n": len(test_df),
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "invalid_predictions": int(
            sum(p == "INVALID" for p in predictions)
        ),
        "total_inference_seconds": float(sum(inference_times)),
        "average_inference_seconds": float(np.mean(inference_times)),
        "seed": SEED,
        "max_new_tokens": MAX_NEW_TOKENS,
        "few_shot_examples": (
            few_shot_examples if mode == "few-shot" else []
        ),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=CATEGORIES,
            zero_division=0,
            output_dict=True
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=CATEGORIES
        ).tolist()
    }

    output_df = test_df.copy()
    output_df["qwen_prediction"] = predictions
    output_df["raw_output"] = raw_outputs
    output_df["inference_seconds"] = inference_times

    csv_path = os.path.join(
        OUTPUT_DIR, f"qwen_{mode.replace('-', '_')}_predictions.csv"
    )

    json_path = os.path.join(
        OUTPUT_DIR, f"qwen_{mode.replace('-', '_')}_metrics.json"
    )

    output_df.to_csv(csv_path, index=False)

    with open(json_path, "w") as f:
        json.dump(results, f, indent=4)

    print(f"\n{mode.upper()} RESULTS")
    print("Accuracy:", round(accuracy, 4))
    print("Macro precision:", round(precision, 4))
    print("Macro recall:", round(recall, 4))
    print("Macro F1:", round(f1, 4))
    print("Invalid predictions:", results["invalid_predictions"])
    print("Total inference time:",
          round(results["total_inference_seconds"], 2), "seconds")
    print("Saved:", csv_path)
    print("Saved:", json_path)

    return results

# --------------------------------------------------
# Main
# --------------------------------------------------

zero_shot_results = evaluate_mode("zero-shot")
few_shot_results = evaluate_mode("few-shot")

summary = {
    "zero-shot": zero_shot_results,
    "few-shot": few_shot_results
}

summary_path = os.path.join(
    OUTPUT_DIR, "qwen_comparison_summary.json"
)

with open(summary_path, "w") as f:
    json.dump(summary, f, indent=4)

print("\nEvaluation complete.")
print("Summary saved:", summary_path)

print("\nGPU memory allocated:",
      round(torch.cuda.memory_allocated() / 1024**3, 2), "GB")

