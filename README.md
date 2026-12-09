# BERT-Based Movie Review Sentiment Classification

A Natural Language Processing (NLP) project that fine-tunes a pre-trained BERT model to classify IMDb movie reviews as **Positive** or **Negative**.

The project covers dataset preparation, text tokenization, BERT fine-tuning, model evaluation, performance visualization, and predictions on new movie reviews.

## Project Overview

- **Project:** BERT Text Classification
- **Task:** Binary Sentiment Analysis
- **Model:** BERT Base Uncased (`bert-base-uncased`)
- **Dataset:** IMDb Movie Reviews
- **Framework:** PyTorch and Hugging Face Transformers
- **Execution Device:** CPU
- **Test Accuracy:** 84.50%

## Objectives

1. Understand the BERT model for NLP classification.
2. Prepare and split the IMDb movie review dataset.
3. Tokenize text using the BERT tokenizer.
4. Fine-tune BERT for binary sentiment classification.
5. Evaluate performance using classification metrics.
6. Visualize training and evaluation results.
7. Predict sentiment for new movie reviews.

## Dataset

**Source:** [IMDb Dataset – Hugging Face](https://huggingface.co/datasets/stanfordnlp/imdb)

The IMDb dataset contains movie reviews labeled with two sentiment classes:

| Label | Sentiment |
|---|---|
| 0 | Negative |
| 1 | Positive |

### Dataset split used

| Dataset | Number of samples |
|---|---:|
| Training | 2,000 |
| Validation | 500 |
| Testing | 1,000 |
| **Total** | **3,500** |

The original IMDb training split was divided into training and validation portions. The test samples were selected separately from the original IMDb test split.

### Class distribution

| Dataset | Negative | Positive |
|---|---:|---:|
| Training | 1,022 | 978 |
| Validation | 235 | 265 |
| Testing | 512 | 488 |

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Scikit-learn
- Pandas
- NumPy
- Matplotlib

## Model Configuration

| Parameter | Value |
|---|---|
| Pre-trained model | BERT Base Uncased |
| Number of classes | 2 |
| Maximum sequence length | 128 |
| Batch size | 8 |
| Number of epochs | 2 |
| Learning rate | 0.00002 |
| Weight decay | 0.01 |
| Random seed | 42 |
| Device | CPU |

## Project Structure

```text
BERT_Text_Classification/
│
├── data/
│   ├── train.csv
│   ├── validation.csv
│   └── test.csv
│
├── models/
│   └── bert_sentiment_model/
│
├── outputs/
│   └── bert_training/
│
├── results/
│   ├── confusion_matrix.csv
│   ├── classification_report.csv
│   ├── test_predictions.csv
│   ├── training_validation_loss.png
│   ├── validation_accuracy.png
│   └── confusion_matrix.png
│
├── prepare_data.py
├── train.py
├── predict.py
├── visualize_results.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/BERT_Text_Classification.git
cd BERT_Text_Classification
```

Replace `YOUR_USERNAME` with your GitHub username.

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## How to Run the Project

Run the following scripts in order.

### Step 1: Prepare the IMDb dataset

```powershell
python prepare_data.py
```

This downloads the IMDb dataset and creates the training, validation, and testing CSV files.

### Step 2: Train the BERT model

```powershell
python train.py
```

This script:

- Loads the prepared datasets.
- Tokenizes movie reviews.
- Loads the pre-trained BERT model.
- Fine-tunes BERT using the training dataset.
- Evaluates performance using validation data.
- Evaluates the final model on unseen test data.
- Saves the trained model and evaluation results.

### Step 3: Predict sentiment

```powershell
python predict.py
```

The prediction script classifies sample movie reviews and accepts a new review from the user.

It displays:

- Predicted sentiment.
- Prediction confidence.
- Negative sentiment probability.
- Positive sentiment probability.

### Step 4: Generate visualizations

```powershell
python visualize_results.py
```

This creates the training loss, validation accuracy, and confusion matrix visualizations.

## Model Performance

### Test Results

| Metric | Score |
|---|---:|
| Accuracy | 84.50% |
| Weighted Precision | 84.51% |
| Weighted Recall | 84.50% |
| Weighted F1-score | 84.50% |

### Classification Report

| Sentiment | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 85.35% | 84.18% | 84.76% | 512 |
| Positive | 83.64% | 84.84% | 84.23% | 488 |
| **Weighted Average** | **84.51%** | **84.50%** | **84.50%** | **1,000** |

### Confusion Matrix

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 431 | 81 |
| Positive | 74 | 414 |

The model correctly classified 845 out of 1,000 test reviews.

## Performance Visualizations

### 1. Training and Validation Loss

![Training and Validation Loss](results/training_validation_loss.png)

Training loss decreased overall, while validation loss increased slightly between the two evaluation epochs.

### 2. Validation Accuracy

![Validation Accuracy](results/validation_accuracy.png)

Validation accuracy improved slightly during fine-tuning.

### 3. Test Confusion Matrix

![Test Confusion Matrix](results/confusion_matrix.png)

The confusion matrix shows the number of correctly and incorrectly classified positive and negative reviews.

## Sample Prediction

**Input review:**

```text
The movie was wonderful, the actors performed brilliantly.
```

**Model output:**

```text
Predicted Sentiment: Positive
Confidence: 98.25%
Negative Probability: 1.75%
Positive Probability: 98.25%
```

The confidence value represents the model's estimated probability, not a guarantee of correctness.

## Key Learnings

- Understanding BERT and transfer learning.
- Working with pre-trained Transformer models.
- Preparing and tokenizing text datasets.
- Fine-tuning BERT for sentiment classification.
- Evaluating NLP models using classification metrics.
- Creating confusion matrices and performance graphs.
- Saving and loading trained Transformer models.
- Performing predictions on new text inputs.

## Future Improvements

- Increase the training dataset size.
- Experiment with additional training epochs and hyperparameters.
- Monitor validation loss to identify possible overfitting.
- Compare BERT with DistilBERT and RoBERTa.
- Build an interactive sentiment analysis application using Streamlit.
- Explore GPU-based training to reduce execution time.

## Conclusion

This project demonstrates an end-to-end BERT-based sentiment classification workflow using IMDb movie reviews.

The fine-tuned model achieved **84.50% test accuracy** on 1,000 unseen reviews. It also supports interactive predictions for new movie reviews.

The project provided practical experience with NLP, Transformers, transfer learning, model evaluation, and deployment preparation.

---

**Project Status:** Completed

**Domain:** Natural Language Processing (NLP) | Deep Learning | Sentiment Analysis