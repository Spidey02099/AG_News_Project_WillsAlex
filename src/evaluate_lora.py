
import os
import re
import json
import time
import numpy as np
import pandas as pd
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# Configuration
# --------------------------------------------------

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"

PROJECT_DIR = os.path.expanduser("~/ag_news_project")

SAMPLE_PATH = os.path.join(
    PROJECT_DIR, "results/evaluation/test_sample_500.csv"
)

ADAPTER_DIR = os.path.join(
    PROJECT_DIR, "models/qwen_lora_agnews"
)

OUTPUT_DIR = os.path.join(
    PROJECT_DIR, "results/evaluation"
)

METRICS_DIR = os.path.join(
    PROJECT_DIR, "results/metrics"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)

CATEGORIES = ["World", "Sports", "Business", "Sci/Tech"]
MAX_NEW_TOKENS = 12

SYSTEM_PROMPT = (
    "You are a news classification system. "
    "Classify each news article into exactly one category: "
    "World, Sports, Business, or Sci/Tech. "
    "Return only the category name."
)

# --------------------------------------------------
# Reproducibility and GPU
# --------------------------------------------------

torch.manual_seed(42)
np.random.seed(42)

assert torch.cuda.is_available(), "CUDA GPU required."

print("GPU:", torch.cuda.get_device_name(0))

# --------------------------------------------------
# Load evaluation sample
# --------------------------------------------------

test_df = pd.read_csv(SAMPLE_PATH)

assert len(test_df) == 500
assert set(test_df["category"].unique()) == set(CATEGORIES)

print("\nEvaluation examples:", len(test_df))
print(test_df["category"].value_counts())

# --------------------------------------------------
# Load tokenizer and base model
# --------------------------------------------------

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("\nLoading base model...")

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True
)

print("\nLoading trained LoRA adapter...")

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_DIR
)

model = model.to("cuda")
model.eval()

print("\nLoRA model loaded.")
print(
    "GPU memory allocated:",
    round(torch.cuda.memory_allocated() / 1024**3, 2),
    "GB"
)

# --------------------------------------------------
# Prediction parser
# --------------------------------------------------

def parse_prediction(raw_output):

    normalized = raw_output.strip().lower()

    for category in CATEGORIES:
        if normalized == category.lower():
            return category

    for category in CATEGORIES:
        pattern = r"^" + re.escape(category.lower()) + r"\b"

        if re.match(pattern, normalized):
            return category

    return "INVALID"

# --------------------------------------------------
# Evaluate LoRA model
# --------------------------------------------------

predictions = []
raw_outputs = []
inference_times = []

print("\nStarting LoRA evaluation...")

for index, row in test_df.iterrows():

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": "Classify this article:\n" + str(row["text"])
        }
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt"
    ).to("cuda")

    start_time = time.time()

    attention_mask = torch.ones_like(inputs)

    with torch.inference_mode():
        outputs = model.generate(
            inputs,
            attention_mask=attention_mask,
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

    predictions.append(prediction)
    raw_outputs.append(raw)
    inference_times.append(elapsed)

    if len(predictions) % 25 == 0:

        print(
            f"{len(predictions)}/{len(test_df)} completed | "
            f"Latest prediction: {prediction}"
        )

# --------------------------------------------------
# Calculate metrics
# --------------------------------------------------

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

report = classification_report(
    y_true,
    y_pred,
    labels=CATEGORIES,
    zero_division=0,
    output_dict=True
)

matrix = confusion_matrix(
    y_true,
    y_pred,
    labels=CATEGORIES
)

results = {
    "model": MODEL_ID,
    "method": "LoRA fine-tuning",
    "adapter": ADAPTER_DIR,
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
    "max_new_tokens": MAX_NEW_TOKENS,
    "classification_report": report,
    "confusion_matrix": matrix.tolist()
}

# --------------------------------------------------
# Save predictions
# --------------------------------------------------

output_df = test_df.copy()

output_df["lora_prediction"] = predictions
output_df["raw_output"] = raw_outputs
output_df["inference_seconds"] = inference_times

prediction_path = os.path.join(
    OUTPUT_DIR,
    "qwen_lora_predictions.csv"
)

output_df.to_csv(prediction_path, index=False)

# --------------------------------------------------
# Save metrics
# --------------------------------------------------

metrics_path = os.path.join(
    METRICS_DIR,
    "qwen_lora_metrics.json"
)

with open(metrics_path, "w") as f:
    json.dump(results, f, indent=4)

print("\n" + "=" * 55)
print("LORA EVALUATION RESULTS")
print("=" * 55)

print(f"Accuracy:        {accuracy:.4f}")
print(f"Macro Precision: {precision:.4f}")
print(f"Macro Recall:    {recall:.4f}")
print(f"Macro F1:        {f1:.4f}")

print(
    "Invalid outputs:",
    results["invalid_predictions"]
)

print(
    "Average inference time:",
    round(results["average_inference_seconds"], 4),
    "seconds"
)

print("\nClassification report:")

print(
    classification_report(
        y_true,
        y_pred,
        labels=CATEGORIES,
        zero_division=0
    )
)

print("\nPredictions saved:", prediction_path)
print("Metrics saved:", metrics_path)

print(
    "\nGPU memory allocated:",
    round(torch.cuda.memory_allocated() / 1024**3, 2),
    "GB"
)

