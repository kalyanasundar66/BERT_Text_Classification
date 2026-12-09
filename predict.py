
# PROJECT: BERT TEXT CLASSIFICATION
# TASK: Predict Sentiment of New Movie Reviews

import torch
import torch.nn.functional as F

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

MODEL_DIR = "models/bert_sentiment_model"
MAX_LENGTH = 128

device = torch.device("cpu")

print("=" * 60)
print("BERT SENTIMENT PREDICTION")
print("=" * 60)

# --------------------------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------------------------

print("\nLoading trained BERT model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR
)

model.to(device)
model.eval()

print("Model loaded successfully!")
print("Device:", device)

# --------------------------------------------------
# 3. PREDICTION FUNCTION
# --------------------------------------------------

def predict_sentiment(review):

    inputs = tokenizer(
        review,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        outputs = model(**inputs)

        probabilities = F.softmax(
            outputs.logits,
            dim=1
        )

    predicted_class = torch.argmax(
        probabilities,
        dim=1
    ).item()

    negative_probability = probabilities[0][0].item()
    positive_probability = probabilities[0][1].item()

    sentiment = (
        "Positive" if predicted_class == 1
        else "Negative"
    )

    confidence = probabilities[0][predicted_class].item() * 100

    return {
        "sentiment": sentiment,
        "confidence": confidence,
        "negative_probability": negative_probability * 100,
        "positive_probability": positive_probability * 100
    }

# --------------------------------------------------
# 4. TEST MOVIE REVIEWS
# --------------------------------------------------

reviews = [
    "This movie was absolutely fantastic. I loved every moment.",

    "The film was boring and disappointing. I would not recommend it.",

    "The acting was excellent and the story was very interesting.",

    "Terrible movie. Poor acting and a very weak storyline.",

    "One of the best movies I have watched this year.",

    "I wasted my time watching this horrible movie."
]

# --------------------------------------------------
# 5. DISPLAY PREDICTIONS
# --------------------------------------------------

print("\nPREDICTION RESULTS")
print("=" * 60)

for index, review in enumerate(reviews, start=1):

    result = predict_sentiment(review)

    print(f"\nReview {index}:")
    print("Text:", review)

    print("\nPredicted Sentiment:", result["sentiment"])
    print(f"Confidence: {result['confidence']:.2f}%")

    print(
        f"Negative Probability: "
        f"{result['negative_probability']:.2f}%"
    )

    print(
        f"Positive Probability: "
        f"{result['positive_probability']:.2f}%"
    )

    print("-" * 60)

# --------------------------------------------------
# 6. INTERACTIVE PREDICTION
# --------------------------------------------------

print("\nTRY YOUR OWN MOVIE REVIEW")

user_review = input("\nEnter a movie review: ").strip()

if user_review:

    result = predict_sentiment(user_review)

    print("\nYOUR PREDICTION")
    print("=" * 60)

    print("Review:", user_review)
    print("Sentiment:", result["sentiment"])
    print(f"Confidence: {result['confidence']:.2f}%")

    print(
        f"Negative: {result['negative_probability']:.2f}%"
    )

    print(
        f"Positive: {result['positive_probability']:.2f}%"
    )

else:
    print("No review entered.")

print("\nPREDICTION TASK COMPLETED!")
