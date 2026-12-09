
# ============================================================
# PROJECT: BERT TEXT CLASSIFICATION
# TASK: Download and Prepare IMDb Dataset
# ============================================================

import os
import pandas as pd

from datasets import load_dataset


# ------------------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------------------

DATA_DIR = "data"

TRAIN_SAMPLES = 2000
VALIDATION_SAMPLES = 500
TEST_SAMPLES = 1000

RANDOM_SEED = 42


# ------------------------------------------------------------
# 2. CREATE DATA DIRECTORY
# ------------------------------------------------------------

os.makedirs(DATA_DIR, exist_ok=True)

print("=" * 60)
print("IMDb DATASET PREPARATION")
print("=" * 60)


# ------------------------------------------------------------
# 3. DOWNLOAD IMDb DATASET
# ------------------------------------------------------------

print("\nDownloading IMDb dataset...")

dataset = load_dataset("stanfordnlp/imdb")

print("\nDataset downloaded successfully!")

print("Original training samples:", len(dataset["train"]))
print("Original testing samples:", len(dataset["test"]))


# ------------------------------------------------------------
# 4. SPLIT TRAINING DATA
# ------------------------------------------------------------

print("\nSplitting training data...")

split_dataset = dataset["train"].train_test_split(
    test_size=0.2,
    seed=RANDOM_SEED,
    stratify_by_column="label"
)


# ------------------------------------------------------------
# 5. SELECT DATA SAMPLES
# ------------------------------------------------------------

train_data = (
    split_dataset["train"]
    .shuffle(seed=RANDOM_SEED)
    .select(range(TRAIN_SAMPLES))
)

validation_data = (
    split_dataset["test"]
    .shuffle(seed=RANDOM_SEED)
    .select(range(VALIDATION_SAMPLES))
)

test_data = (
    dataset["test"]
    .shuffle(seed=RANDOM_SEED)
    .select(range(TEST_SAMPLES))
)


# ------------------------------------------------------------
# 6. CONVERT DATASETS INTO DATAFRAMES
# ------------------------------------------------------------

train_df = pd.DataFrame(train_data)

validation_df = pd.DataFrame(validation_data)

test_df = pd.DataFrame(test_data)


# ------------------------------------------------------------
# 7. SAVE CSV FILES
# ------------------------------------------------------------

train_df.to_csv(
    os.path.join(DATA_DIR, "train.csv"),
    index=False
)

validation_df.to_csv(
    os.path.join(DATA_DIR, "validation.csv"),
    index=False
)

test_df.to_csv(
    os.path.join(DATA_DIR, "test.csv"),
    index=False
)


# ------------------------------------------------------------
# 8. DISPLAY DATASET INFORMATION
# ------------------------------------------------------------

print("\nDATASET PREPARATION COMPLETED")

print("\nTraining Dataset:", train_df.shape)

print("Validation Dataset:", validation_df.shape)

print("Testing Dataset:", test_df.shape)


# ------------------------------------------------------------
# 9. CHECK CLASS DISTRIBUTION
# ------------------------------------------------------------

print("\nTraining Label Distribution:")

print(train_df["label"].value_counts().sort_index())

print("\nValidation Label Distribution:")

print(validation_df["label"].value_counts().sort_index())

print("\nTesting Label Distribution:")

print(test_df["label"].value_counts().sort_index())


# ------------------------------------------------------------
# 10. DISPLAY SAMPLE REVIEWS
# ------------------------------------------------------------

print("\nSAMPLE MOVIE REVIEWS")

for index, row in train_df.head(3).iterrows():

    sentiment = (
        "Positive" if row["label"] == 1
        else "Negative"
    )

    print("\nReview:", row["text"][:200])

    print("Sentiment:", sentiment)


print("\nAll dataset files saved successfully!")

print("Location:", DATA_DIR)
