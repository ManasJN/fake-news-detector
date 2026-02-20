"""
predict.py
----------
Provides a simple prediction interface for classifying news articles as Real or Fake.
Uses the trained models and TF-IDF vectorizer saved by train_model.py.

Usage:
    python predict.py                          # Interactive mode (prompts for input)
    python predict.py --model lr              # Use Logistic Regression (default)
    python predict.py --model rf              # Use Random Forest
"""

import argparse
import joblib
import os

from data_preprocessing import clean_text, load_vectorizer

# ─── Configuration ────────────────────────────────────────────────────────────

MODEL_PATHS = {
    'lr': 'models/logistic_regression.pkl',   # Logistic Regression
    'rf': 'models/random_forest.pkl',          # Random Forest
}

VECTORIZER_PATH = 'models/tfidf_vectorizer.pkl'


# ─── Core Prediction Function ─────────────────────────────────────────────────

def predict_news(news_text: str, model, vectorizer) -> dict:
    """
    Classify a news article as Real or Fake with a confidence score.
    
    How it works:
      1. Clean the input text (same steps as during training)
      2. Transform it using the TF-IDF vectorizer (same fitted vectorizer)
      3. Predict the label (0=Fake, 1=Real)
      4. Get probability scores via predict_proba()
    
    Args:
        news_text : Raw news headline or full article text
        model     : Trained sklearn classifier (LR or RF)
        vectorizer: Fitted TfidfVectorizer
    
    Returns:
        Dictionary with:
          - prediction: "REAL" or "FAKE"
          - confidence: float (0–100 %)
          - raw_proba:  [P(fake), P(real)] tuple
    """
    if not news_text or not news_text.strip():
        return {"error": "Input text is empty. Please provide a news article."}

    # Step 1: Apply the same cleaning used during training
    cleaned = clean_text(news_text)
    
    if not cleaned:
        return {"error": "Text became empty after cleaning. Try a longer article."}

    # Step 2: Transform text → TF-IDF feature vector (as a sparse matrix row)
    X = vectorizer.transform([cleaned])

    # Step 3: Predict class label
    label_code = model.predict(X)[0]          # 0 = Fake, 1 = Real

    # Step 4: Get probability for each class [P(fake), P(real)]
    probabilities = model.predict_proba(X)[0]

    prediction  = "REAL" if label_code == 1 else "FAKE"
    confidence  = probabilities[label_code] * 100   # Confidence in the predicted class
    fake_prob   = probabilities[0] * 100
    real_prob   = probabilities[1] * 100

    return {
        "prediction" : prediction,
        "confidence" : round(confidence, 2),
        "fake_prob"  : round(fake_prob, 2),
        "real_prob"  : round(real_prob, 2),
    }


def load_model(model_key: str = 'lr'):
    """
    Load a trained model from disk.
    
    Args:
        model_key: 'lr' for Logistic Regression, 'rf' for Random Forest
    """
    if model_key not in MODEL_PATHS:
        raise ValueError(f"Unknown model '{model_key}'. Choose from: {list(MODEL_PATHS.keys())}")
    
    path = MODEL_PATHS[model_key]
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found at '{path}'.\n"
            "Please run train_model.py first to train and save the models."
        )
    
    print(f"[INFO] Loading model: {path}")
    return joblib.load(path)


def print_result(result: dict, news_text: str):
    """Pretty-print the prediction result to the console."""
    if "error" in result:
        print(f"\n  ⚠️  Error: {result['error']}")
        return

    label_emoji = "✅" if result['prediction'] == "REAL" else "🚨"
    bar_real = "█" * int(result['real_prob'] / 5)    # Visual bar out of 20 chars
    bar_fake = "█" * int(result['fake_prob'] / 5)

    print("\n" + "─" * 60)
    print(f"  📰 NEWS TEXT (first 100 chars): {news_text[:100]}...")
    print("─" * 60)
    print(f"  {label_emoji}  PREDICTION  : {result['prediction']}")
    print(f"  📊  CONFIDENCE  : {result['confidence']}%")
    print(f"\n  Probability Breakdown:")
    print(f"    REAL  [{bar_real:<20}] {result['real_prob']}%")
    print(f"    FAKE  [{bar_fake:<20}] {result['fake_prob']}%")
    print("─" * 60)

    # Interpretation hint
    if result['confidence'] >= 85:
        print("  ℹ️  High confidence prediction.")
    elif result['confidence'] >= 65:
        print("  ℹ️  Moderate confidence — consider cross-checking with other sources.")
    else:
        print("  ⚠️  Low confidence — treat this result with caution.")
    print()


# ─── Interactive / CLI Entry Point ────────────────────────────────────────────

def run_interactive(model, vectorizer):
    """Run an interactive loop where the user can paste news text and get predictions."""
    print("\n" + "="*60)
    print("  🇮🇳  Indian Fake News Detector — Interactive Mode")
    print("="*60)
    print("  Paste a news headline or article text and press Enter.")
    print("  Type 'quit' or 'exit' to stop.\n")

    while True:
        try:
            user_input = input("📋 Enter news text: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[INFO] Exiting. Goodbye!")
            break

        if user_input.lower() in ('quit', 'exit', 'q'):
            print("[INFO] Exiting. Goodbye!")
            break

        if not user_input:
            print("  ⚠️  Please enter some text.\n")
            continue

        result = predict_news(user_input, model, vectorizer)
        print_result(result, user_input)


def run_batch_examples(model, vectorizer):
    """Run a few hardcoded example predictions to demonstrate the system."""
    examples = [
        # (description, text)
        (
            "Plausible political news",
            "Prime Minister Narendra Modi inaugurated the new metro rail line in Ahmedabad, "
            "saying it would benefit lakhs of daily commuters and reduce traffic congestion."
        ),
        (
            "Sensational viral claim",
            "BREAKING: Scientists confirm that drinking cow urine cures cancer completely "
            "in just 3 days. Government suppressing this secret treatment from the public!"
        ),
        (
            "Economic news",
            "India's GDP growth rate for Q3 stood at 6.5% according to the Ministry of "
            "Statistics, slightly below analyst estimates of 6.8% due to weaker exports."
        ),
        (
            "Viral misinformation style",
            "SHARE URGENTLY! A WhatsApp message claims 5G towers are secretly injecting "
            "microchips into people through the air. Government denies but evidence is clear!"
        ),
    ]

    print("\n" + "="*60)
    print("  🇮🇳  Indian Fake News Detector — Demo Predictions")
    print("="*60)

    for desc, text in examples:
        print(f"\n  [EXAMPLE] {desc}")
        result = predict_news(text, model, vectorizer)
        print_result(result, text)


def main():
    parser = argparse.ArgumentParser(description="Indian Fake News Detector")
    parser.add_argument(
        '--model', choices=['lr', 'rf'], default='lr',
        help="Model to use: 'lr' = Logistic Regression, 'rf' = Random Forest (default: lr)"
    )
    parser.add_argument(
        '--demo', action='store_true',
        help="Run demo predictions instead of interactive mode"
    )
    args = parser.parse_args()

    # Load model and vectorizer from disk
    try:
        model      = load_model(args.model)
        vectorizer = load_vectorizer(VECTORIZER_PATH)
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        return

    if args.demo:
        run_batch_examples(model, vectorizer)
    else:
        run_interactive(model, vectorizer)


if __name__ == "__main__":
    main()
