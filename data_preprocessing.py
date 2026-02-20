"""
data_preprocessing.py
---------------------
Handles all text cleaning and NLP preprocessing steps.
This is Step 1 in our pipeline: raw text → clean text → TF-IDF features.
"""

import re
import string
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import os

# Download required NLTK resources (only needed once)
def download_nltk_resources():
    """Download all required NLTK data packages."""
    packages = ['stopwords', 'wordnet', 'omw-1.4', 'punkt']
    for pkg in packages:
        nltk.download(pkg, quiet=True)

download_nltk_resources()

# Initialize lemmatizer (converts words to base form, e.g., "running" → "run")
lemmatizer = WordNetLemmatizer()

# Load English stopwords (common words like "the", "is", "at" that carry little meaning)
STOP_WORDS = set(stopwords.words('english'))

# Add India-specific common filler words that don't help classification
INDIA_SPECIFIC_STOPWORDS = {
    'said', 'government', 'india', 'indian', 'minister', 'state',
    'according', 'also', 'new', 'year', 'one', 'two', 'three'
}
STOP_WORDS.update(INDIA_SPECIFIC_STOPWORDS)


def clean_text(text: str) -> str:
    """
    Clean a single piece of news text through multiple steps.
    
    Steps:
      1. Lowercase everything
      2. Remove URLs (http://... or https://...)
      3. Remove punctuation
      4. Remove digits/numbers
      5. Remove extra whitespace
      6. Tokenize, remove stopwords, and lemmatize
    
    Args:
        text: Raw news text string
    
    Returns:
        Cleaned text string ready for vectorization
    """
    if not isinstance(text, str):
        return ""

    # Step 1: Lowercase
    text = text.lower()

    # Step 2: Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)

    # Step 3: Remove punctuation using translation table
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Step 4: Remove numbers
    text = re.sub(r'\d+', '', text)

    # Step 5: Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    # Step 6: Tokenize → remove stopwords → lemmatize
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in STOP_WORDS and len(word) > 2]

    return ' '.join(tokens)


def load_and_preprocess(filepath: str) -> tuple:
    """
    Load CSV dataset, validate it, and apply text cleaning.
    
    Expected CSV columns: title, text, label
    Label values: 'real' or 'fake' (case-insensitive)
    
    Args:
        filepath: Path to the CSV file
    
    Returns:
        Tuple of (cleaned_texts, labels) as pandas Series
    """
    print(f"[INFO] Loading dataset from: {filepath}")
    df = pd.read_csv(filepath)

    # Validate required columns exist
    required_cols = {'title', 'text', 'label'}
    missing = required_cols - set(df.columns.str.lower())
    if missing:
        raise ValueError(f"[ERROR] Missing columns in CSV: {missing}")

    # Standardize column names to lowercase
    df.columns = df.columns.str.lower()

    # Drop rows where text or label is missing
    df.dropna(subset=['text', 'label'], inplace=True)

    # Combine title + text for richer features
    # More text = better signal for TF-IDF
    df['combined'] = df['title'].fillna('') + ' ' + df['text'].fillna('')

    print(f"[INFO] Total samples: {len(df)}")
    print(f"[INFO] Label distribution:\n{df['label'].value_counts()}\n")

    # Clean all text (this may take a minute for large datasets)
    print("[INFO] Cleaning text... (this may take a moment)")
    df['cleaned_text'] = df['combined'].apply(clean_text)

    # Encode labels: 'real' → 1, 'fake' → 0
    df['label_encoded'] = df['label'].str.lower().map({'real': 1, 'fake': 0})

    # Drop rows where label wasn't recognized
    df.dropna(subset=['label_encoded'], inplace=True)
    df['label_encoded'] = df['label_encoded'].astype(int)

    print(f"[INFO] Preprocessing complete. Clean samples: {len(df)}")
    return df['cleaned_text'], df['label_encoded']


def build_tfidf_vectorizer(texts, max_features: int = 10000, ngram_range: tuple = (1, 2)):
    """
    Fit a TF-IDF vectorizer on the training texts and transform them.
    
    TF-IDF (Term Frequency-Inverse Document Frequency):
    - Gives HIGH weight to words that appear often in ONE article but rarely across ALL articles
    - These distinctive words are the most useful for classification
    
    Args:
        texts: Iterable of cleaned text strings (training set only!)
        max_features: Keep only the top N most important words (reduces memory)
        ngram_range: (1,2) means use single words AND pairs of words as features
    
    Returns:
        Tuple of (fitted_vectorizer, transformed_feature_matrix)
    """
    print(f"[INFO] Building TF-IDF vectorizer (max_features={max_features}, ngrams={ngram_range})")
    
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,   # Includes bigrams like "fake news", "prime minister"
        sublinear_tf=True,          # Apply log scaling to term frequencies
        min_df=2,                   # Ignore words appearing in fewer than 2 documents
    )
    
    X = vectorizer.fit_transform(texts)
    print(f"[INFO] TF-IDF matrix shape: {X.shape}  (samples × features)")
    return vectorizer, X


def save_vectorizer(vectorizer, path: str = "models/tfidf_vectorizer.pkl"):
    """Save the fitted vectorizer to disk so we can reuse it during prediction."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(vectorizer, path)
    print(f"[INFO] Vectorizer saved to: {path}")


def load_vectorizer(path: str = "models/tfidf_vectorizer.pkl"):
    """Load a previously saved vectorizer from disk."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"[ERROR] Vectorizer not found at: {path}. Run train_model.py first.")
    return joblib.load(path)
