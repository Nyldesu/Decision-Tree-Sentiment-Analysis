# ==============================
# Decision Tree Sentiment Analysis (IMDB CSV)
# ==============================

import pandas as pd
import nltk
import string

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ------------------------------
# NLTK Setup (run once)
# ------------------------------
nltk.download("stopwords")

# ------------------------------
# Load CSV Dataset
# ------------------------------
df = pd.read_csv("imdb_10K_sentimnets_reviews.csv")

# Safety check
df = df.dropna()

# Convert sentiment to string labels (recommended for reports)
df["sentiment"] = df["sentiment"].map({1: "positive", 0: "negative"})

# ------------------------------
# Text Preprocessing
# ------------------------------
stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))

def preprocess_text(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    tokens = [stemmer.stem(w) for w in tokens if w not in stop_words]
    return " ".join(tokens)

df["review"] = df["review"].apply(preprocess_text)

# ------------------------------
# Train-Test Split
# ------------------------------
X = df["review"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ------------------------------
# Pipeline: TF-IDF + Decision Tree
# ------------------------------
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2)
    )),
    ("dt", DecisionTreeClassifier(
        criterion="gini",
        max_depth=25,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42
    ))
])

# ------------------------------
# Train Model
# ------------------------------
pipeline.fit(X_train, y_train)

# ------------------------------
# Evaluate Model
# ------------------------------
y_pred = pipeline.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n",
      classification_report(y_test, y_pred, zero_division=0))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ------------------------------
# Predict New Reviews
# ------------------------------
def predict_sentiment(text):
    return pipeline.predict([text])[0]

samples = [
    "This movie was absolutely amazing!",
    "Worst film I have ever watched",
    "The movie was okay but not great",
    "I would never recommend this movie"
]

print("\nSample Predictions:")
for s in samples:
    print(f"Text: {s}")
    print("Predicted Sentiment:", predict_sentiment(s))
    print("-" * 40)
