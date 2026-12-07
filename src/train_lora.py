
import os
import json
import time
import random
import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    get_linear_schedule_with_warmup
)
from peft import LoraConfig, get_peft_model, TaskType

# --------------------------------------------------
# Configuration
# --------------------------------------------------

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
PROJECT_DIR = os.path.expanduser("~/ag_news_project")

TRAIN_PATH = os.path.join(PROJECT_DIR, "data/train.csv")
MODEL_DIR = os.path.join(PROJECT_DIR, "models/qwen_lora_agnews")
RESULT_DIR = os.path.join(PROJECT_DIR, "results/metrics")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

CATEGORIES = ["World", "Sports", "Business", "Sci/Tech"]

SEED = 42
TRAIN_PER_CATEGORY = 1000
EPOCHS = 1
BATCH_SIZE = 1
GRAD_ACCUMULATION = 8
LEARNING_RATE = 2e-4
MAX_LENGTH = 384

LORA_R = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05

SYSTEM_PROMPT = (
    "You are a news classification system. "
    "Classify each news article into exactly one category: "
    "World, Sports, Business, or Sci/Tech. "
    "Return only the category name."
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

assert torch.cuda.is_available(), "CUDA GPU is required."

# --------------------------------------------------
# Load balanced training subset
# --------------------------------------------------

print("Loading AG News training data...")

train_df = pd.read_csv(TRAIN_PATH)

selected = []

for category in CATEGORIES:
    category_df = train_df[
        train_df["category"] == category
    ]

    sampled = category_df.sample(
        n=TRAIN_PER_CATEGORY,
        random_state=SEED
    )

    selected.append(sampled)

train_df = pd.concat(
    selected,
    ignore_index=True
).sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

print("Training examples:", len(train_df))
print(train_df["category"].value_counts())

assert len(train_df) == 4000

# --------------------------------------------------
# Load tokenizer
# --------------------------------------------------

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# --------------------------------------------------
# Prepare conversational training examples
# --------------------------------------------------

class NewsDataset(Dataset):

    def __init__(self, dataframe):
        self.examples = []

        for _, row in dataframe.iterrows():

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

            prompt_ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True
            )

            full_messages = messages + [
                {
                    "role": "assistant",
                    "content": row["category"]
                }
            ]

            full_ids = tokenizer.apply_chat_template(
                full_messages,
                tokenize=True,
                add_generation_prompt=False
            )

            # Mask prompt tokens so loss is calculated
            # only on the assistant's category response.
            response_ids = full_ids[len(prompt_ids):]

            if not response_ids:
                continue

            # Preserve the complete response while
            # truncating long article prompts.
            available_prompt = MAX_LENGTH - len(response_ids)

            if available_prompt <= 0:
                raise ValueError("Response exceeds maximum sequence length.")

            prompt_ids = prompt_ids[-available_prompt:]

            input_ids = prompt_ids + response_ids
            labels = (
                [-100] * len(prompt_ids)
                + response_ids
            )

            self.examples.append({
                "input_ids": torch.tensor(
                    input_ids,
                    dtype=torch.long
                ),
                "labels": torch.tensor(
                    labels,
                    dtype=torch.long
                )
            })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


print("\nTokenizing training examples...")

dataset = NewsDataset(train_df)

print("Usable examples:", len(dataset))

assert len(dataset) == 4000

def collate_fn(batch):

    input_ids = pad_sequence(
        [item["input_ids"] for item in batch],
        batch_first=True,
        padding_value=tokenizer.pad_token_id
    )

    labels = pad_sequence(
        [item["labels"] for item in batch],
        batch_first=True,
        padding_value=-100
    )

    lengths = torch.tensor(
        [len(item["input_ids"]) for item in batch]
    )

    attention_mask = (
        torch.arange(input_ids.size(1)).unsqueeze(0)
        < lengths.unsqueeze(1)
    ).long()

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }


loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn,
    num_workers=0
)

# --------------------------------------------------
# Load base model
# --------------------------------------------------

print("\nLoading Qwen base model...")

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True
)

model.config.use_cache = False

model.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs={
        "use_reentrant": False
    }
)

model.enable_input_require_grads()

# --------------------------------------------------
# Configure LoRA
# --------------------------------------------------

lora_config = LoraConfig(
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj"
    ],
    bias="none",
    task_type=TaskType.CAUSAL_LM
)

model = get_peft_model(model, lora_config)
model = model.to("cuda")

model.print_trainable_parameters()

# --------------------------------------------------
# Optimizer and learning-rate scheduler
# --------------------------------------------------

optimizer = torch.optim.AdamW(
    [
        p for p in model.parameters()
        if p.requires_grad
    ],
    lr=LEARNING_RATE
)

total_steps = (
    len(loader) * EPOCHS
    // GRAD_ACCUMULATION
)

warmup_steps = max(1, int(total_steps * 0.03))

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=warmup_steps,
    num_training_steps=total_steps
)

# --------------------------------------------------
# Training
# --------------------------------------------------

print("\nStarting LoRA training...")

start_time = time.time()

model.train()
optimizer.zero_grad(set_to_none=True)

loss_history = []
running_loss = 0.0

torch.cuda.reset_peak_memory_stats()

for epoch in range(EPOCHS):

    epoch_loss = 0.0

    for step, batch in enumerate(loader):

        batch = {
            key: value.to("cuda")
            for key, value in batch.items()
        }

        outputs = model(**batch)

        loss = outputs.loss
        loss_value = loss.item()

        (loss / GRAD_ACCUMULATION).backward()

        running_loss += loss_value
        epoch_loss += loss_value

        if (step + 1) % GRAD_ACCUMULATION == 0:

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        if (step + 1) % 100 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Step {step + 1}/{len(loader)} | "
                f"Loss: {loss_value:.4f}"
            )

    # Handle any remaining gradients.
    if len(loader) % GRAD_ACCUMULATION != 0:

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

    average_loss = epoch_loss / len(loader)
    loss_history.append(average_loss)

    print(
        f"\nEpoch {epoch + 1} average loss: "
        f"{average_loss:.4f}"
    )

# --------------------------------------------------
# Save adapter and results
# --------------------------------------------------

training_seconds = time.time() - start_time

print("\nSaving LoRA adapter...")

model.save_pretrained(MODEL_DIR)
tokenizer.save_pretrained(MODEL_DIR)

peak_gpu_memory = (
    torch.cuda.max_memory_allocated() / 1024**3
)

results = {
    "base_model": MODEL_ID,
    "fine_tuning_method": "LoRA",
    "training_examples": len(dataset),
    "examples_per_category": TRAIN_PER_CATEGORY,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "gradient_accumulation": GRAD_ACCUMULATION,
    "learning_rate": LEARNING_RATE,
    "max_sequence_length": MAX_LENGTH,
    "lora_rank": LORA_R,
    "lora_alpha": LORA_ALPHA,
    "lora_dropout": LORA_DROPOUT,
    "target_modules": lora_config.target_modules,
    "seed": SEED,
    "training_loss": loss_history,
    "training_seconds": training_seconds,
    "peak_gpu_memory_gb": peak_gpu_memory
}

metrics_path = os.path.join(
    RESULT_DIR,
    "lora_training_metrics.json"
)

with open(metrics_path, "w") as f:
    json.dump(results, f, indent=4)

print("\nTraining complete.")
print("Adapter saved:", MODEL_DIR)
print("Metrics saved:", metrics_path)
print("Training time:", round(training_seconds, 2), "seconds")
print("Peak GPU memory:", round(peak_gpu_memory, 2), "GB")

