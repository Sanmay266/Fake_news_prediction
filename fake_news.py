# -*- coding: utf-8 -*-
"""Fake News Detection

Classifies news articles as REAL or FAKE using TF-IDF and Logistic Regression.
"""

import os
import re

import joblib
import kagglehub
import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

nltk.download('stopwords')

# Download latest version
path = kagglehub.dataset_download("clmentbisaillon/fake-and-real-news-dataset")

print("Path to dataset files:", path)

fake = pd.read_csv(os.path.join(path, "Fake.csv"))
true = pd.read_csv(os.path.join(path, "True.csv"))

print(fake.shape)
print(true.shape)

fake["label"] = 0   # Fake
true["label"] = 1   # Real

df = pd.concat([fake, true], axis=0)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

df.head()

df = df.drop(["title", "subject", "date"], axis=1)
df["text"] = df["text"].astype(str)

df.isnull().sum()

stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = text.split()
    text = [word for word in text if word not in stop_words]
    return " ".join(text)

df["clean_text"] = df["text"].apply(clean_text)

df[["clean_text", "label"]].head()

X = df["clean_text"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression()
model.fit(X_train_vec, y_train)

y_pred = model.predict(X_test_vec)

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

joblib.dump(model, "fake_news_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")

model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

def predict_news(text):
    text = clean_text(text)
    text_vec = vectorizer.transform([text])
    pred = model.predict(text_vec)[0]
    return "REAL" if pred == 1 else "FAKE"

if __name__ == "__main__":
    sample_news = """
    Breaking: Scientists discover a new method to store renewable energy efficiently.
    """
    print(predict_news(sample_news))