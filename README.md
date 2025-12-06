# Fake News Detection

A machine learning model to classify news articles as **REAL** or **FAKE** using Natural Language Processing and Logistic Regression.

## Features

- Text preprocessing (lowercase, URL removal, stopword removal)
- TF-IDF vectorization (5000 features)
- Logistic Regression classifier
- Model persistence with joblib

## Installation

```bash
pip install -r requirements.txt
```

## Dataset

Uses the [Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) from Kaggle. The script downloads it automatically via `kagglehub`.

## Usage

Run the script to train the model:

```bash
python fake_news.py
```

Use the `predict_news()` function to classify text:

```python
from fake_news import predict_news

result = predict_news("Your news article text here")
print(result)  # "REAL" or "FAKE"
```

## Model Output

- `fake_news_model.pkl` - Trained Logistic Regression model
- `tfidf_vectorizer.pkl` - Fitted TF-IDF vectorizer
