
import pandas as pd
import os

# Create processed dataset folder
os.makedirs("dataset/processed", exist_ok=True)

# Original rating to sentiment mapping
label_mapping = {
    0: 0,  # Negative
    1: 0,  # Negative
    2: 1,  # Neutral
    3: 2,  # Positive
    4: 2   # Positive
}

sentiment_names = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

files = {
    "train": "dataset/raw/train.jsonl",
    "validation": "dataset/raw/validation.jsonl",
    "test": "dataset/raw/test.jsonl"
}

for split, file_path in files.items():

    print(f"\nProcessing {split} dataset...")

    df = pd.read_json(file_path, lines=True)

    # Keep only required columns
    df = df[["id", "text", "label"]].copy()

    # Convert five rating classes into three sentiment classes
    df["sentiment_label"] = df["label"].map(label_mapping)

    # Add readable sentiment names
    df["sentiment"] = df["sentiment_label"].map(sentiment_names)

    # Remove original label column
    df = df.drop(columns=["label"])
    # Save processed dataset
    output_path = f"dataset/processed/{split}.csv"
    df.to_csv(output_path, index=False)

    print("Dataset shape:", df.shape)
    print("\nSentiment distribution:")
    print(df["sentiment"].value_counts())

    print("\nSaved:", output_path)

print("\nAll datasets processed successfully!")
