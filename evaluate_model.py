 
import pandas as pd
import torch

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Model path
MODEL_PATH = "models/bert_sentiment_model_v2"

# Configuration
MAX_LENGTH = 128
BATCH_SIZE = 2

device = torch.device("cpu")
torch.set_num_threads(2)

# Load test dataset
test_df = pd.read_csv("dataset/processed/test.csv")

print("Test dataset loaded successfully!")
print("Test samples:", len(test_df))

# Load trained model and tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.to(device)
model.eval()

# Prepare test reviews
reviews = test_df["text"].astype(str).tolist()
true_labels = test_df["sentiment_label"].tolist()

all_predictions = []

# Predict in batches
print("\nEvaluating model on test dataset...")

for start in range(0, len(reviews), BATCH_SIZE):

    batch_reviews = reviews[start:start + BATCH_SIZE]

    inputs = tokenizer(
        batch_reviews,
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)

    predictions = torch.argmax(
        outputs.logits,
        dim=1
    )

    all_predictions.extend(predictions.cpu().tolist())

# Calculate evaluation metrics
accuracy = accuracy_score(
    true_labels,
    all_predictions
)

print("\n========== FINAL TEST RESULTS ==========")

print("Test Accuracy:", round(accuracy, 4))

print("\nClassification Report:")

print(
    classification_report(
        true_labels,
        all_predictions,
        labels=[0, 1, 2],
        target_names=["Negative", "Neutral", "Positive"],
        zero_division=0
    )
)

# Confusion matrix
cm = confusion_matrix(
    true_labels,
    all_predictions,
    labels=[0, 1, 2]
)

print("\nConfusion Matrix:")
print(cm)

print("\nFinal model evaluation completed!")
