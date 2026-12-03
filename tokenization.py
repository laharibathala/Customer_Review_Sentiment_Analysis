
from transformers import AutoTokenizer

# Load pretrained BERT tokenizer
MODEL_NAME = "bert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Sample customer reviews
reviews = [
    "This product is excellent. I really love it!",
    "The product is average, nothing special.",
    "Very poor quality. I am disappointed."
]

# Tokenize reviews
encoding = tokenizer(
    reviews,
    padding=True,
    truncation=True,
    max_length=128,
    return_tensors="pt"
)

print("Original Reviews:")
for review in reviews:
    print(review)

print("\nTokenized Output:")
print(encoding)

print("\nInput IDs:")
print(encoding["input_ids"])

print("\nAttention Mask:")
print(encoding["attention_mask"])

print("\nTokens:")
for review in reviews:
    print(tokenizer.tokenize(review))

print("\nBERT Tokenization Completed!")
