
# PROJECT: BERT TEXT CLASSIFICATION
# TASK: Visualize Training and Evaluation Results

import os
import json
import matplotlib.pyplot as plt
import pandas as pd

# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

OUTPUT_DIR = "outputs"
RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)

print("=" * 60)
print("BERT MODEL PERFORMANCE VISUALIZATION")
print("=" * 60)

# --------------------------------------------------
# 2. LOAD TRAINING HISTORY
# --------------------------------------------------

print("\nSearching for training history...")

history_files = []

for root, dirs, files in os.walk(OUTPUT_DIR):
    if "trainer_state.json" in files:
        history_files.append(
            os.path.join(root, "trainer_state.json")
        )

if not history_files:
    raise FileNotFoundError(
        "trainer_state.json not found. "
        "Please check your outputs/checkpoint folders."
    )

# Select checkpoint with the highest training step
best_history_file = None
best_step = -1

for file_path in history_files:
    with open(file_path, "r", encoding="utf-8") as file:
        state = json.load(file)

    step = state.get("global_step", 0)

    if step > best_step:
        best_step = step
        best_history_file = file_path

print("Training history found:", best_history_file)

with open(best_history_file, "r", encoding="utf-8") as file:
    training_state = json.load(file)

log_history = training_state["log_history"]

# Separate training and evaluation records
train_logs = [
    item for item in log_history
    if "loss" in item and "eval_loss" not in item
]

eval_logs = [
    item for item in log_history
    if "eval_loss" in item
]

print("Training log records:", len(train_logs))
print("Evaluation log records:", len(eval_logs))

# --------------------------------------------------
# 3. TRAINING AND VALIDATION LOSS
# --------------------------------------------------

print("\nCreating loss graph...")

if train_logs and eval_logs:

    train_steps = [
        item["step"] for item in train_logs
    ]

    train_losses = [
        item["loss"] for item in train_logs
    ]

    eval_steps = [
        item["step"] for item in eval_logs
    ]

    eval_losses = [
        item["eval_loss"] for item in eval_logs
    ]

    plt.figure(figsize=(9, 5))

    plt.plot(
        train_steps,
        train_losses,
        marker="o",
        label="Training Loss"
    )

    plt.plot(
        eval_steps,
        eval_losses,
        marker="s",
        label="Validation Loss"
    )

    plt.title("BERT Training and Validation Loss")
    plt.xlabel("Training Steps")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "training_validation_loss.png"
        ),
        dpi=300
    )

    plt.close()

    print("Loss graph saved successfully!")

else:
    print("Training or evaluation loss records unavailable.")

# --------------------------------------------------
# 4. VALIDATION ACCURACY
# --------------------------------------------------

print("\nCreating validation accuracy graph...")

if eval_logs:

    epochs = [
        item["epoch"] for item in eval_logs
    ]

    accuracies = [
        item["eval_accuracy"] * 100
        for item in eval_logs
        if "eval_accuracy" in item
    ]

    accuracy_epochs = [
        item["epoch"] for item in eval_logs
        if "eval_accuracy" in item
    ]

    plt.figure(figsize=(8, 5))

    plt.plot(
        accuracy_epochs,
        accuracies,
        marker="o",
        linewidth=2,
        label="Validation Accuracy"
    )

    plt.title("BERT Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.xticks(accuracy_epochs)
    plt.ylim(0, 100)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "validation_accuracy.png"
        ),
        dpi=300
    )

    plt.close()

    print("Accuracy graph saved successfully!")

else:
    print("Validation accuracy records unavailable.")

# --------------------------------------------------
# 5. CONFUSION MATRIX VISUALIZATION
# --------------------------------------------------

print("\nCreating confusion matrix...")

confusion_file = os.path.join(
    RESULTS_DIR,
    "confusion_matrix.csv"
)

if os.path.exists(confusion_file):

    cm = pd.read_csv(
        confusion_file,
        index_col=0
    )

    plt.figure(figsize=(7, 5))

    plt.imshow(cm.values, interpolation="nearest")
    plt.title("BERT Test Confusion Matrix")
    plt.colorbar()

    classes = ["Negative", "Positive"]

    plt.xticks(
        range(len(classes)),
        classes
    )

    plt.yticks(
        range(len(classes)),
        classes
    )

    plt.xlabel("Predicted Sentiment")
    plt.ylabel("Actual Sentiment")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):

            plt.text(
                j,
                i,
                str(cm.iloc[i, j]),
                ha="center",
                va="center"
            )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            RESULTS_DIR,
            "confusion_matrix.png"
        ),
        dpi=300
    )

    plt.close()

    print("Confusion matrix saved successfully!")

else:
    print("Confusion matrix CSV not found.")

# --------------------------------------------------
# 6. FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("VISUALIZATION COMPLETED")
print("=" * 60)

print("\nGenerated files:")

for filename in [
    "training_validation_loss.png",
    "validation_accuracy.png",
    "confusion_matrix.png"
]:

    filepath = os.path.join(RESULTS_DIR, filename)

    if os.path.exists(filepath):
        print("-", filepath)

print("\nAll available visualizations saved!")
