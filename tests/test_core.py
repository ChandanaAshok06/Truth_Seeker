import verification as v
from text_utils import remove_source_marks, validate_input

ARTICLES = [{"title": "headline", "link": "https://example.com"}]


def run(similarity, label, probability):
    return v.judge("some claim", ARTICLES, lambda c, t: [similarity],
                   lambda c, t: (label, probability))[0]


def test_dateline_is_removed():
    assert remove_source_marks("WASHINGTON (Reuters) - Senate votes.") == "Senate votes."


def test_input_validation():
    assert validate_input("short")
    assert validate_input("word " * 200)
    assert validate_input("India launches a new satellite") is None


def test_no_articles_is_unverified():
    assert v.judge("claim", [], None, None) == (v.UNVERIFIED, [])


def test_similar_headline_can_contradict():
    assert run(0.95, "contradiction", 0.9) == v.CONTRADICTED


def test_support():
    assert run(0.9, "entailment", 0.9) == v.SUPPORTED


def test_off_topic_or_unsure_is_unverified():
    assert run(0.2, "entailment", 0.99) == v.UNVERIFIED
    assert run(0.9, "entailment", 0.4) == v.UNVERIFIED


def test_query_keeps_numbers_and_not():
    assert v.search_query("India did not win 10 medals") == "India did not win 10 medals"
