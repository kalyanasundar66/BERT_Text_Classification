
# PROJECT: BERT TEXT CLASSIFICATION
# TASK: Fine-tune BERT on IMDb Movie Reviews

import os
import numpy as np
import pandas as pd
import torch

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "bert-base-uncased"

TRAIN_FILE = "data/train.csv"
VALIDATION_FILE = "data/validation.csv"
TEST_FILE = "data/test.csv"

MODEL_DIR = "models/bert_sentiment_model"
OUTPUT_DIR = "outputs/bert_training"
RESULTS_DIR = "results"

MAX_LENGTH = 128
BATCH_SIZE = 8
EPOCHS = 2
LEARNING_RATE = 2e-5

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

print("=" * 60)
print("BERT TEXT CLASSIFICATION - IMDb")
print("=" * 60)

device = torch.device("cpu")
print("\nTraining device:", device)

# --------------------------------------------------
# 2. LOAD DATASETS
# --------------------------------------------------

print("\nLoading IMDb datasets...")

train_df = pd.read_csv(TRAIN_FILE)
validation_df = pd.read_csv(VALIDATION_FILE)
test_df = pd.read_csv(TEST_FILE)

print("Training samples:", len(train_df))
print("Validation samples:", len(validation_df))
print("Testing samples:", len(test_df))

# Check missing values
for name, df in [
    ("Training", train_df),
    ("Validation", validation_df),
    ("Testing", test_df)
]:
    if df[["text", "label"]].isnull().any().any():
        raise ValueError(f"Missing text or label found in {name} dataset.")

    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)

# --------------------------------------------------
# 3. CONVERT TO HUGGING FACE DATASETS
# --------------------------------------------------

print("\nConverting datasets...")

train_dataset = Dataset.from_pandas(train_df, preserve_index=False)
validation_dataset = Dataset.from_pandas(
    validation_df, preserve_index=False
)
test_dataset = Dataset.from_pandas(test_df, preserve_index=False)

# --------------------------------------------------
# 4. LOAD BERT TOKENIZER
# --------------------------------------------------

print("\nLoading BERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# --------------------------------------------------
# 5. TOKENIZATION
# --------------------------------------------------

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH
    )

print("\nTokenizing training dataset...")
tokenized_train = train_dataset.map(
    tokenize_function,
    batched=True
)

print("Tokenizing validation dataset...")
tokenized_validation = validation_dataset.map(
    tokenize_function,
    batched=True
)

print("Tokenizing testing dataset...")
tokenized_test = test_dataset.map(
    tokenize_function,
    batched=True
)

# Remove original text column
tokenized_train = tokenized_train.remove_columns(["text"])
tokenized_validation = tokenized_validation.remove_columns(["text"])
tokenized_test = tokenized_test.remove_columns(["text"])

# --------------------------------------------------
# 6. LOAD PRETRAINED BERT MODEL
# --------------------------------------------------

print("\nLoading pretrained BERT model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

# --------------------------------------------------
# 7. EVALUATION METRICS
# --------------------------------------------------

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=1)

    accuracy = accuracy_score(labels, predictions)

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            average="weighted",
            zero_division=0
        )
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }

# --------------------------------------------------
# 8. TRAINING CONFIGURATION
# --------------------------------------------------

print("\nConfiguring training arguments...")

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,

    eval_strategy="epoch",
    save_strategy="epoch",

    learning_rate=LEARNING_RATE,

    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,

    num_train_epochs=EPOCHS,

    weight_decay=0.01,

    logging_strategy="steps",
    logging_steps=50,

    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    greater_is_better=True,

    fp16=False,
    report_to="none",

    dataloader_num_workers=0,
    seed=42,
    use_cpu=True
)

# --------------------------------------------------
# 9. INITIALIZE TRAINER
# --------------------------------------------------

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_validation,
    processing_class=tokenizer,
    compute_metrics=compute_metrics
)

# --------------------------------------------------
# 10. TRAIN BERT MODEL
# --------------------------------------------------

print("\nStarting BERT fine-tuning...")
print("Please wait. CPU training may take some time.")

train_result = trainer.train()

print("\nTraining completed!")

# --------------------------------------------------
# 11. SAVE BEST MODEL
# --------------------------------------------------

print("\nSaving trained model...")

trainer.save_model(MODEL_DIR)
tokenizer.save_pretrained(MODEL_DIR)

print("Model saved successfully:", MODEL_DIR)

# --------------------------------------------------
# 12. VALIDATION EVALUATION
# --------------------------------------------------

print("\nFinal validation evaluation:")

validation_results = trainer.evaluate(
    eval_dataset=tokenized_validation
)

for key, value in validation_results.items():
    if isinstance(value, (int, float)):
        print(f"{key}: {value:.4f}")

# --------------------------------------------------
# 13. TEST DATASET EVALUATION
# --------------------------------------------------

print("\nEvaluating on unseen test dataset...")

test_results = trainer.predict(tokenized_test)

test_predictions = np.argmax(
    test_results.predictions,
    axis=1
)

test_labels = test_results.label_ids

print("\nTEST CLASSIFICATION REPORT")
print("=" * 60)

report = classification_report(
    test_labels,
    test_predictions,
    target_names=["Negative", "Positive"],
    digits=4,
    zero_division=0
)

print(report)

# --------------------------------------------------
# 14. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(test_labels, test_predictions)

print("\nCONFUSION MATRIX")
print(cm)

# Save confusion matrix
cm_df = pd.DataFrame(
    cm,
    index=["Actual Negative", "Actual Positive"],
    columns=["Predicted Negative", "Predicted Positive"]
)

cm_df.to_csv(
    os.path.join(RESULTS_DIR, "confusion_matrix.csv")
)

# --------------------------------------------------
# 15. SAVE TEST PREDICTIONS
# --------------------------------------------------

predictions_df = test_df.copy()

predictions_df["actual_sentiment"] = [
    "Positive" if label == 1 else "Negative"
    for label in test_labels
]

predictions_df["predicted_label"] = test_predictions

predictions_df["predicted_sentiment"] = [
    "Positive" if label == 1 else "Negative"
    for label in test_predictions
]

predictions_df.to_csv(
    os.path.join(RESULTS_DIR, "test_predictions.csv"),
    index=False
)

# Save classification report
report_dict = classification_report(
    test_labels,
    test_predictions,
    target_names=["Negative", "Positive"],
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report_dict).transpose().to_csv(
    os.path.join(RESULTS_DIR, "classification_report.csv")
)

# --------------------------------------------------
# 16. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("BERT TEXT CLASSIFICATION COMPLETED")
print("=" * 60)

print("Training samples:", len(train_df))
print("Validation samples:", len(validation_df))
print("Testing samples:", len(test_df))

print(
    "Test Accuracy:",
    f"{accuracy_score(test_labels, test_predictions):.4f}"
)

print("\nSaved Files:")
print("- Trained model:", MODEL_DIR)
print("- Confusion matrix: results/confusion_matrix.csv")
print("- Classification report: results/classification_report.csv")
print("- Test predictions: results/test_predictions.csv")

print("\nPROJECT TASK COMPLETED!")
