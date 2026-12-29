"""Train the TF-IDF classifier and report honest metrics.  Usage: python train.py"""
import csv
import json

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from text_utils import remove_source_marks

SEED = 42


def load_articles(clean: bool = True) -> pd.DataFrame:
    frames = []
    for path, label in (("data/new_fake.csv", 0), ("data/new_true.csv", 1)):
        frame = pd.read_csv(path).dropna(subset=["text"])[["text"]]
        frame["label"] = label
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    if clean:
        data["text"] = data["text"].map(remove_source_marks)
    # Remove duplicates BEFORE splitting, or copies land in both train and test.
    data = data[data["text"].str.len() > 30]
    return data.drop_duplicates(subset="text")


def load_liar() -> pd.DataFrame:
    """Short fact-checked claims: a much harder, different kind of text."""
    raw = pd.read_csv("data/train.tsv", sep="\t", header=None, quoting=csv.QUOTE_NONE)
    labels = {"true": 1, "mostly-true": 1, "false": 0, "pants-fire": 0}
    raw = raw[raw[1].isin(labels)]  # drop the in-between ratings
    return pd.DataFrame({"text": raw[2], "label": raw[1].map(labels)})


def fit(data: pd.DataFrame):
    x_train, x_test, y_train, y_test = train_test_split(
        data["text"], data["label"], test_size=0.2, random_state=SEED, stratify=data["label"]
    )
    model = make_pipeline(
        TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, max_df=0.95),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    )
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    return model, {
        "test_size": len(y_test),
        "accuracy": round(accuracy_score(y_test, predicted), 4),
        "f1": round(f1_score(y_test, predicted), 4),
    }


def main():
    _, leaky = fit(load_articles(clean=False))
    model, cleaned = fit(load_articles(clean=True))
    liar = load_liar()
    predicted = model.predict(liar["text"])
    metrics = {
        "with_source_marks": leaky,
        "source_marks_removed": cleaned,
        "liar_claims": {
            "test_size": len(liar),
            "accuracy": round(accuracy_score(liar["label"], predicted), 4),
            "f1": round(f1_score(liar["label"], predicted), 4),
            "majority_baseline": round(liar["label"].value_counts(normalize=True).max(), 4),
        },
    }
    joblib.dump(model, "model/tfidf.joblib", compress=3)
    with open("model/metrics.json", "w") as handle:
        json.dump(metrics, handle, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
