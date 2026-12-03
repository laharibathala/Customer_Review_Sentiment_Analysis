
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_PATH = "models/bert_sentiment_model_v2"

# Load saved model and tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

model.eval()

sentiment_labels = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

def predict_sentiment(review):

    inputs = tokenizer(
        review,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=1)

    predicted_class = torch.argmax(probabilities, dim=1).item()

    confidence = probabilities[0][predicted_class].item()

    return sentiment_labels[predicted_class], confidence


# Test reviews
reviews = [
    "This product is amazing. I really love it!",
    "The product is okay, nothing special.",
    "Very poor quality. I am disappointed."
]

for review in reviews:

    sentiment, confidence = predict_sentiment(review)

    print("\nReview:", review)
    print("Predicted Sentiment:", sentiment)
    print("Confidence:", f"{confidence:.2%}")
