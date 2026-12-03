
import os
import pandas as pd
import torch

from torch.utils.data import TensorDataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from sklearn.metrics import accuracy_score, classification_report

# Configuration
MODEL_NAME = "bert-base-uncased"
MODEL_PATH = "models/bert_sentiment_model_v2"

MAX_LENGTH = 128
BATCH_SIZE = 2
EPOCHS = 1
LEARNING_RATE = 2e-5

torch.set_num_threads(2)
device = torch.device("cpu")

print("Using device:", device)

# Load datasets
train_df = pd.read_csv("dataset/processed/train.csv")
val_df = pd.read_csv("dataset/processed/validation.csv")

# Select larger balanced samples
train_df = (
    train_df.groupby("sentiment_label", group_keys=False)
    .sample(n=300, random_state=42)
    .reset_index(drop=True)
)

val_df = (
    val_df.groupby("sentiment_label", group_keys=False)
    .sample(n=100, random_state=42)
    .reset_index(drop=True)
)

print("Training samples:", len(train_df))
print("Validation samples:", len(val_df))

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Tokenize datasets
train_encodings = tokenizer(
    train_df["text"].astype(str).tolist(),
    padding="max_length",
    truncation=True,
    max_length=MAX_LENGTH,
    return_tensors="pt"
)

val_encodings = tokenizer(
    val_df["text"].astype(str).tolist(),
    padding="max_length",
    truncation=True,
    max_length=MAX_LENGTH,
    return_tensors="pt"
)

# Convert labels
train_labels = torch.tensor(
    train_df["sentiment_label"].tolist(),
    dtype=torch.long
)

val_labels = torch.tensor(
    val_df["sentiment_label"].tolist(),
    dtype=torch.long
)

# Create datasets
train_dataset = TensorDataset(
    train_encodings["input_ids"],
    train_encodings["attention_mask"],
    train_labels
)

val_dataset = TensorDataset(
    val_encodings["input_ids"],
    val_encodings["attention_mask"],
    val_labels
)

# Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE
)

# Load pretrained BERT
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3,
    id2label={
        0: "Negative",
        1: "Neutral",
        2: "Positive"
    },
    label2id={
        "Negative": 0,
        "Neutral": 1,
        "Positive": 2
    }
)

model.to(device)
# Optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)
# Training
print("\nStarting improved BERT training...")
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for step, batch in enumerate(train_loader):
        input_ids, attention_mask, labels = [
            item.to(device) for item in batch
        ]
        optimizer.zero_grad()
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        if (step + 1) % 50 == 0:
            print(
                f"Epoch {epoch + 1} | "
                f"Batch {step + 1}/{len(train_loader)}"
            )
    avg_loss = total_loss / len(train_loader)
    print(
        f"\nEpoch {epoch + 1}/{EPOCHS} "
        f"- Training Loss: {avg_loss:.4f}"
    )
# Validation
print("\nEvaluating improved model...")
model.eval()
all_predictions = []
all_labels = []
total_val_loss = 0
with torch.no_grad():
    for batch in val_loader:
        input_ids, attention_mask, labels = [
            item.to(device) for item in batch
        ]
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        total_val_loss += outputs.loss.item()
        predictions = torch.argmax(
            outputs.logits,
            dim=1
        )
        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
accuracy = accuracy_score(all_labels, all_predictions)
print("\nValidation Loss:", round(
    total_val_loss / len(val_loader), 4
))
print("Validation Accuracy:", round(accuracy, 4))
print("\nClassification Report:")
print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=["Negative", "Neutral", "Positive"],
        zero_division=0
    )
)
# Save improved model separately
os.makedirs(MODEL_PATH, exist_ok=True)
model.save_pretrained(MODEL_PATH)
tokenizer.save_pretrained(MODEL_PATH)
print("\nImproved BERT model saved successfully!")
print("Saved location:", MODEL_PATH)
print("Training completed!")
