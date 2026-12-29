# Truth Seeker: interview notes

## 30-second pitch
"Truth Seeker checks a news claim against live headlines. I started with a text classifier that scored very high, then a code review with an AI assistant showed it was relying on publisher fingerprints. So I changed the design: evidence from news sources decides the verdict, and the classifier is only a secondary signal."

## Flow
claim → input check → news search → similarity filter → support/contradict model → verdict

| File | Job |
|---|---|
| `fake_news_app.py` | Screen and model loading |
| `verification.py` | Search and verdict logic |
| `text_utils.py` | Cleaning and input checks |
| `train.py` | Training and metrics |
| `tests/` | Unit tests |

## The story to tell (data leakage)
- 99.8% of the "real" articles contained "Reuters", against 1.3% of the fake ones.
- The first DistilBERT model, on a sample of 100 real articles, called 100% real with the usual text and only 15% real with the Reuters marks removed.
- It rated an invented "aliens took over the White House" story with a Reuters dateline as 99.8% real.
- After cleaning, TF-IDF still scores 98% on similar articles but 46% on LIAR claims: it learned writing style, not truth.

## Likely questions
**Why TF-IDF?** Fast, small (about 100 KB) and easy to inspect. It is a baseline, not a fact checker.

**What happened to DistilBERT?** The first version learned the shortcut, so I removed it from the app. `train_bert.py` retrains it on cleaned data; I would only use it if it did better on unseen sources.

**Why isn't similarity enough?** "X happened" and "X did not happen" look very similar. A second model checks the direction.

**What is the weakest part?** It reads headlines only, and the full pipeline has not been measured yet.

**What next?** Label 100+ recent claims, measure the pipeline, tune the thresholds, then compare full article text.

**How would you scale it?** Put the models behind an API, cache search results, batch model calls.

## Be ready for
- "Did you use AI tools?" Answer honestly: yes, and explain what you checked and understand.
- Only claim what you can explain. Read `verification.py` and its tests line by line.
- These fixes were made with Claude. Present them as such if asked.
