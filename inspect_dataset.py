
import pandas as pd
import os

# Dataset folder
data_path = "dataset/raw"

files = [
    "train.jsonl",
    "validation.jsonl",
    "test.jsonl"
]

for file in files:

    file_path = os.path.join(data_path, file)

    print("\n" + "=" * 50)
    print("FILE:", file)
    print("=" * 50)

    # Read JSONL file
    df = pd.read_json(file_path, lines=True)

    print("\nDataset Shape:")
    print(df.shape)

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nFirst 3 Records:")
    print(df.head(3).to_string())

    print("\nMissing Values:")
    print(df.isnull().sum())