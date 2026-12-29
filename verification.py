"""Find related headlines and check whether they support or contradict a claim.

The models are passed in as functions, so this logic can be tested without them.
"""
from urllib.parse import quote_plus

import feedparser
import requests

SUPPORTED = "Supported by news coverage"
CONTRADICTED = "Contradicted by news coverage"
MIXED = "Sources disagree"
UNVERIFIED = "Not enough evidence"


def search_query(claim: str) -> str:
    # Keep numbers and words like "not": they change what a claim means.
    return " ".join(claim.split()[:12])


def fetch_headlines(claim: str, api_key: str = None, limit: int = 8) -> list:
    """Return [{'title', 'link'}] from Google News and, if a key is set, NewsAPI."""
    query = search_query(claim)
    found = []
    try:
        url = f"https://news.google.com/rss/search?q={quote_plus(query)}"
        response = requests.get(url, timeout=8)
        response.raise_for_status()
        entries = feedparser.parse(response.content).entries[:limit]
        found += [{"title": e.title, "link": e.link} for e in entries]
    except requests.RequestException:
        pass
    if api_key:
        try:
            response = requests.get(
                "https://newsapi.org/v2/everything",
                params={"q": query, "sortBy": "relevancy", "pageSize": limit},
                headers={"X-Api-Key": api_key},
                timeout=8,
            )
            response.raise_for_status()
            found += [{"title": a["title"], "link": a["url"]} for a in response.json()["articles"]]
        except (requests.RequestException, KeyError, ValueError):
            pass
    return list({item["title"]: item for item in found}.values())


def judge(claim, articles, similarity, stance, min_similarity=0.55, min_stance=0.70):
    """Combine the evidence into a verdict.

    similarity(claim, titles) -> one score per title (same topic?)
    stance(claim, title)      -> (label, probability); label is
                                 'entailment', 'contradiction' or 'neutral'
    """
    if not articles:
        return UNVERIFIED, []
    scores = similarity(claim, [a["title"] for a in articles])
    evidence = []
    for article, score in zip(articles, scores):
        if score < min_similarity:
            continue  # different topic, so it proves nothing
        label, probability = stance(claim, article["title"])
        if probability < min_stance:
            label = "neutral"
        evidence.append({**article, "similarity": float(score), "stance": label})
    evidence.sort(key=lambda e: e["similarity"], reverse=True)
    support = sum(e["stance"] == "entailment" for e in evidence)
    against = sum(e["stance"] == "contradiction" for e in evidence)
    if support and against:
        return MIXED, evidence
    if support:
        return SUPPORTED, evidence
    if against:
        return CONTRADICTED, evidence
    return UNVERIFIED, evidence
