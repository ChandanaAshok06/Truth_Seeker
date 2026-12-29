"""Text cleaning and input checks shared by training and the app."""
import re

MIN_CHARS, MAX_CHARS = 10, 512

# Words that reveal WHERE an article came from, not whether it is true.
_DATELINE = re.compile(r"^.{0,100}?\(reuters\)\s*-?\s*", re.I)
_SOURCE_MARKS = re.compile(
    r"\breuters\b|21st century wire|featured image.*$|getty images|pic\.twitter\.com/\S+|https?://\S+",
    re.I,
)


def remove_source_marks(text: str) -> str:
    """Strip publisher fingerprints so a model cannot use them as a shortcut."""
    text = _DATELINE.sub("", str(text))
    text = _SOURCE_MARKS.sub(" ", text)
    return " ".join(text.split())


def validate_input(text: str):
    """Return an error message, or None if the claim can be analysed."""
    text = (text or "").strip()
    if len(text) < MIN_CHARS:
        return f"Please enter at least {MIN_CHARS} characters."
    if len(text) > MAX_CHARS:
        return f"Please keep the claim under {MAX_CHARS} characters."
    if len(set(text.split())) < 3:
        return "Please enter a full sentence (at least 3 different words)."
    return None
