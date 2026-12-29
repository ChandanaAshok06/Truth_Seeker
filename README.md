# 📰 Truth Seeker

A Streamlit app that checks a short news claim against live headlines.

## How it works
1. Search Google News (and NewsAPI, if a key is set) for the claim.
2. Keep headlines on the same topic (`all-MiniLM-L6-v2` sentence embeddings).
3. Ask a language-inference model (`cross-encoder/nli-distilroberta-base`) whether each headline supports, contradicts or is neutral to the claim.
4. Report: supported, contradicted, sources disagree, or not enough evidence.

A TF-IDF + logistic regression classifier gives a secondary writing-style score. It does not decide the verdict.

## Results of the style classifier
| Test | Accuracy | F1 |
|---|---|---|
| Articles, publisher marks left in | 98.7% | 98.8% |
| Articles, publisher marks removed | 98.3% | 98.4% |
| LIAR short claims (never seen in training) | 46.5% | 27.6% |

Always guessing the most common LIAR label gives 56.2%. High accuracy on the article dataset therefore does **not** mean the model detects false claims.

## Run it
```bash
pip install -r requirements.txt
streamlit run fake_news_app.py
```
Python 3.11 or newer. The two language models download on first run. Optionally put `NEWS_API_KEY=...` in a `.env` file.

## Develop
```bash
python train.py          # retrain the style classifier
python -m pytest tests/  # unit tests
python train_bert.py     # optional DistilBERT experiment (GPU; not used by the app)
```

## Limitations
- Only headlines are compared, not full articles.
- English only; thresholds are not yet tuned on labelled claims.
- The verdict pipeline has not been evaluated for accuracy.
- Training articles are mostly older US politics and world news.

## Author
Chandana A ([@ChandanaAshok06](https://github.com/ChandanaAshok06))
