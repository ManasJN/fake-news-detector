"""
train_model.py
--------------
Trains Logistic Regression and Random Forest classifiers on the preprocessed data.
Evaluates both models and saves the best one for later use in predict.py.

Run this script first before using predict.py.
Usage: python train_model.py
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# Import our custom preprocessing module
from data_preprocessing import (
    load_and_preprocess,
    build_tfidf_vectorizer,
    save_vectorizer
)

# ─── Configuration ────────────────────────────────────────────────────────────

DATA_PATH       = "data/indian_news.csv"   # Path to your CSV dataset
MODEL_DIR       = "models"                  # Directory to save trained models
TEST_SIZE       = 0.2                       # 20% data used for testing
RANDOM_STATE    = 42                        # For reproducibility
MAX_TFIDF_FEATS = 10000                     # Top N TF-IDF features to keep

# ─── Helper Functions ──────────────────────────────────────────────────────────

def evaluate_model(model, X_test, y_test, model_name: str) -> dict:
    """
    Evaluate a trained model on the test set.
    Prints a full classification report and plots a confusion matrix.
    
    Args:
        model: Trained sklearn classifier
        X_test: Test feature matrix
        y_test: True labels for test set
        model_name: Name string used in print/plot headers
    
    Returns:
        Dictionary with accuracy, precision, recall, f1 scores
    """
    y_pred = model.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)

    print(f"\n{'='*55}")
    print(f"  Model: {model_name}")
    print(f"{'='*55}")
    print(f"  Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print(f"\n  Full Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Fake', 'Real']))

    # Plot confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Predicted Fake', 'Predicted Real'],
        yticklabels=['Actual Fake', 'Actual Real']
    )
    plt.title(f'Confusion Matrix — {model_name}')
    plt.tight_layout()
    plot_path = os.path.join(MODEL_DIR, f"confusion_matrix_{model_name.replace(' ', '_')}.png")
    plt.savefig(plot_path)
    plt.close()
    print(f"  Confusion matrix saved to: {plot_path}")

    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1}


def save_model(model, filename: str):
    """Serialize a trained model to disk using joblib."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, filename)
    joblib.dump(model, path)
    print(f"[INFO] Model saved to: {path}")


# ─── Main Training Pipeline ────────────────────────────────────────────────────

def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    # ── Step 1: Load & preprocess data ─────────────────────────────────────
    print("\n[STEP 1] Loading and preprocessing data...")
    texts, labels = load_and_preprocess(DATA_PATH)

    # ── Step 2: TF-IDF Vectorization ────────────────────────────────────────
    print("\n[STEP 2] Vectorizing text with TF-IDF...")
    vectorizer, X = build_tfidf_vectorizer(texts, max_features=MAX_TFIDF_FEATS)
    y = labels.values

    # Save vectorizer — predict.py will need the SAME one to transform new text
    save_vectorizer(vectorizer, path=os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl"))

    # ── Step 3: Train/Test Split ─────────────────────────────────────────────
    print("\n[STEP 3] Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y           # Ensures balanced fake/real ratio in both splits
    )
    print(f"  Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

    # ── Step 4: Train Model 1 — Logistic Regression ──────────────────────────
    print("\n[STEP 4a] Training Logistic Regression...")
    # C=1.0 controls regularization strength (higher C = less regularization)
    # max_iter=1000 gives enough iterations to converge on text data
    lr_model = LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE, n_jobs=-1)
    lr_model.fit(X_train, y_train)
    print("  Training complete!")

    # ── Step 5: Train Model 2 — Random Forest ────────────────────────────────
    print("\n[STEP 4b] Training Random Forest (this takes longer)...")
    # n_estimators=200: use 200 decision trees (more = more accurate but slower)
    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=30,               # Limit tree depth to avoid overfitting
        random_state=RANDOM_STATE,
        n_jobs=-1                   # Use all CPU cores
    )
    rf_model.fit(X_train, y_train)
    print("  Training complete!")

    # ── Step 6: Evaluate Both Models ─────────────────────────────────────────
    print("\n[STEP 5] Evaluating models...")
    lr_results = evaluate_model(lr_model, X_test, y_test, "Logistic Regression")
    rf_results = evaluate_model(rf_model, X_test, y_test, "Random Forest")

    # ── Step 7: Save Both Models ──────────────────────────────────────────────
    print("\n[STEP 6] Saving models...")
    save_model(lr_model, "logistic_regression.pkl")
    save_model(rf_model, "random_forest.pkl")

    # ── Step 8: Compare and Recommend ────────────────────────────────────────
    print("\n" + "="*55)
    print("  MODEL COMPARISON SUMMARY")
    print("="*55)
    comparison = pd.DataFrame({
        'Logistic Regression': lr_results,
        'Random Forest': rf_results
    }).T
    print(comparison.to_string())
    
    best_model_name = "Logistic Regression" if lr_results['f1'] >= rf_results['f1'] else "Random Forest"
    print(f"\n  ✅ Recommended model: {best_model_name} (best F1-score)")
    print("\n[INFO] Training complete! Run predict.py to make predictions.\n")


if __name__ == "__main__":
    main()
