"""Benchmark several models on the same train/test split (run: python benchmark.py)."""
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

df = pd.read_csv("spam_data.tsv", sep="\t", header=None, names=["label", "message"]).dropna()
X_tr, X_te, y_tr, y_te = train_test_split(df["message"], df["label"], test_size=0.20, random_state=42, stratify=df["label"])
tfidf = lambda: TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))
models = {
    "Baseline (always Ham)": DummyClassifier(strategy="most_frequent"),
    "Naive Bayes (alpha = 1.0)": MultinomialNB(alpha=1.0),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Linear SVM": LinearSVC(),
    "Naive Bayes (alpha = 0.1) - FINAL": MultinomialNB(alpha=0.1),
}
print(f"{'Model':38s}{'Acc':>8s}{'Prec':>8s}{'Recall':>8s}{'F1':>8s}   (spam class)")
for name, clf in models.items():
    p = Pipeline([("tfidf", tfidf()), ("clf", clf)]).fit(X_tr, y_tr).predict(X_te)
    print(f"{name:38s}{accuracy_score(y_te,p):8.4f}{precision_score(y_te,p,pos_label='spam',zero_division=0):8.4f}"
          f"{recall_score(y_te,p,pos_label='spam'):8.4f}{f1_score(y_te,p,pos_label='spam'):8.4f}")
