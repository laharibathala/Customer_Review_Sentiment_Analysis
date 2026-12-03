
import pandas as pd

files = {
    "Train": "dataset/raw/train.jsonl",
    "Validation": "dataset/raw/validation.jsonl",
    "Test": "dataset/raw/test.jsonl"
}

for name, path in files.items():
    df = pd.read_json(path, lines=True)

    print("\n" + "=" * 45)
    print(name, "DATASET")
    print("=" * 45)

    print("\nLabel values:")
    print(sorted(df["label"].unique()))

    print("\nLabel distribution:")
    print(df["label"].value_counts().sort_index())

    print("\nLabel text values:")
    print(df["label_text"].value_counts().sort_index())
