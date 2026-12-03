
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load training dataset
df = pd.read_csv("dataset/processed/train.csv")

# Basic information
print("Dataset Shape:", df.shape)

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe(include="all"))

# Sentiment distribution
print("\nSentiment Distribution:")
print(df["sentiment"].value_counts())

# Calculate review length
df["review_length"] = df["text"].astype(str).apply(
    lambda x: len(x.split())
)

print("\nReview Length Statistics:")
print(df["review_length"].describe())

# Plot sentiment distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="sentiment", order=[
    "Negative", "Neutral", "Positive"
])
plt.title("Customer Review Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.tight_layout()
plt.savefig("dataset/processed/sentiment_distribution.png")
plt.show()

# Plot review length distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["review_length"], bins=50, kde=True)
plt.title("Customer Review Length Distribution")
plt.xlabel("Number of Words")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("dataset/processed/review_length_distribution.png")
plt.show()

print("\nEDA completed successfully!")
