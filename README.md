# 🇮🇳 Indian Fake News Detector

A beginner-friendly machine learning system to classify Indian news articles as **Real** or **Fake** using NLP and scikit-learn.

---

## 📁 Project Structure

```
fake_news_detector/
│
├── data/
│   └── indian_news.csv          ← Your dataset goes here (title, text, label)
│
├── models/                      ← Created automatically after training
│   ├── tfidf_vectorizer.pkl
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   └── confusion_matrix_*.png
│
├── data_preprocessing.py        ← Text cleaning + TF-IDF vectorization
├── train_model.py               ← Train + evaluate both models
├── predict.py                   ← Make predictions on new text
├── generate_sample_data.py      ← (Optional) Generate sample dataset
├── requirements.txt             ← All Python packages needed
└── README.md                    ← This file
```

---

## ⚙️ Setup Instructions

### Step 1: Create a virtual environment (recommended)
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate
```

### Step 2: Install required libraries
```bash
pip install -r requirements.txt
```

### Step 3: Prepare your dataset

Your CSV file must have these exact columns:

| Column | Description | Example |
|--------|-------------|---------|
| `title` | News headline | "PM Modi inaugurates new metro" |
| `text`  | Full article body | "Prime Minister Narendra Modi..." |
| `label` | Ground truth | `real` or `fake` |

Save it as `data/indian_news.csv`.

**Don't have a dataset yet?** Generate a sample one:
```bash
python generate_sample_data.py
```

---

## 🚀 Running the System

### Step 4: Train the models
```bash
python train_model.py
```

This will:
- Load and clean your CSV data
- Build TF-IDF features
- Train Logistic Regression and Random Forest
- Print accuracy, precision, recall, F1 scores
- Save confusion matrix plots
- Save all models to `models/` folder

Expected output:
```
[STEP 1] Loading and preprocessing data...
[STEP 2] Vectorizing text with TF-IDF...
[STEP 3] Splitting data...

Model: Logistic Regression
  Accuracy  : 0.9250  (92.50%)
  Precision : 0.9300
  Recall    : 0.9200
  F1-Score  : 0.9250

Model: Random Forest
  Accuracy  : 0.9100  (91.00%)
  ...

✅ Recommended model: Logistic Regression
```

### Step 5: Make predictions

**Interactive mode** (type your own news):
```bash
python predict.py
# or with Random Forest:
python predict.py --model rf
```

**Demo mode** (see example predictions):
```bash
python predict.py --demo
```

Expected prediction output:
```
──────────────────────────────────────────────────────────
  📰 NEWS TEXT: Prime Minister Modi inaugurated...
──────────────────────────────────────────────────────────
  ✅  PREDICTION  : REAL
  📊  CONFIDENCE  : 91.34%

  Probability Breakdown:
    REAL  [██████████████████  ] 91.34%
    FAKE  [█                   ] 8.66%
──────────────────────────────────────────────────────────
  ℹ️  High confidence prediction.
```

---

## 🧠 How It Works (Beginner Explanation)

```
Raw Text
   │
   ▼
┌─────────────────────────────────┐
│        data_preprocessing.py   │
│                                 │
│  1. Lowercase everything        │
│  2. Remove URLs & punctuation   │
│  3. Remove stopwords            │
│     ("the", "is", "at"...)      │
│  4. Lemmatize words             │
│     ("running" → "run")         │
│  5. TF-IDF Vectorization        │
│     (text → numbers)            │
└─────────────────────────────────┘
   │
   ▼
┌─────────────────────────────────┐
│          train_model.py         │
│                                 │
│  Model 1: Logistic Regression   │
│  • Fast, great baseline         │
│  • Works well with text         │
│                                 │
│  Model 2: Random Forest         │
│  • 200 decision trees           │
│  • Captures complex patterns    │
└─────────────────────────────────┘
   │
   ▼
┌─────────────────────────────────┐
│            predict.py           │
│                                 │
│  Input : News text              │
│  Output: REAL / FAKE + %        │
└─────────────────────────────────┘
```

### Key Concepts

**TF-IDF** (Term Frequency – Inverse Document Frequency):
- Words that appear often in *one article* but rarely across *all articles* get high scores
- These distinctive words (e.g., "microchip", "secretly", "breaking urgent") help identify fake news

**Logistic Regression**:
- Learns a weight for each word/phrase
- High-weight fake words: "suppressed", "share urgently", "secret plan"
- High-weight real words: "inaugurated", "according to ministry", "quarterly results"

**Random Forest**:
- Trains 200 mini decision trees, each learning different patterns
- Combines all their votes for the final prediction
- More powerful but slower than Logistic Regression

**predict_proba()**:
- Returns `[P(fake), P(real)]` — probability for each class
- Example: `[0.08, 0.92]` means 92% confident it's Real
- Low confidence (<65%) means you should cross-check the article

---

## 📊 Metrics Explained

| Metric | What it means |
|--------|---------------|
| **Accuracy** | % of all predictions that were correct |
| **Precision** | Of all articles predicted Real, how many actually were? |
| **Recall** | Of all actually Real articles, how many did we catch? |
| **F1-Score** | Balance between Precision and Recall (best single metric) |
| **Confusion Matrix** | Table showing correct vs incorrect predictions for each class |

---

## 🔧 Customisation Tips

- **Larger dataset** → better accuracy (try Kaggle's LIAR or WELFake datasets)
- **Add more stopwords** → edit `INDIA_SPECIFIC_STOPWORDS` in `data_preprocessing.py`
- **Try different models** → add PassiveAggressiveClassifier or SVM in `train_model.py`
- **Tune TF-IDF** → change `max_features` or `ngram_range` in `data_preprocessing.py`
- **More RF trees** → increase `n_estimators` in `train_model.py` for better accuracy

---

## 📦 Dataset Sources (Real Indian News)

- [WELFake Dataset](https://zenodo.org/record/4561253) — 72,000 news articles
- [IFND Dataset](https://github.com/dorathoat/IFND) — Indian Fake News Detection
- [Kaggle: Fake and Real News](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
- [Vishvas News](https://vishvasnews.com/) — Indian fact-checking site for labelled data

---

## ❓ Troubleshooting

**`ModuleNotFoundError`**: Run `pip install -r requirements.txt`

**`FileNotFoundError: Model not found`**: Run `python train_model.py` first

**`Missing columns in CSV`**: Ensure your CSV has exactly: `title`, `text`, `label`

**Low accuracy (<70%)**:
- Your dataset may be too small (use 1000+ samples)
- Labels may be inconsistent
- Try increasing `max_features` in `build_tfidf_vectorizer()`
