"""
Clean and deduplicate reviews before embedding.

Semantic clustering only works if near-identical Play Store copies
and empty rows are removed first.
"""

import re


def clean_review(text) -> str:
    if text is None:
        return ""
    text = str(text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"([!?.,])\1+", r"\1", text)
    return text.strip()


def prepare_reviews(reviews: list[dict]) -> tuple[list[dict], dict]:
    """Return cleaned, de-duplicated reviews and a small stats dict."""
    original = len(reviews)
    cleaned = []
    for r in reviews:
        text = clean_review(r.get("text"))
        if len(text) < 8:
            continue
        row = {**r, "text": text, "original_text": r.get("text", text)}
        cleaned.append(row)

    seen = set()
    unique = []
    for r in cleaned:
        key = r["text"].lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(r)

    for i, r in enumerate(unique, start=1):
        r["id"] = i
        words = r["text"].split()
        r["word_count"] = len(words)
        r["character_count"] = len(r["text"])

    meta = {
        "original_reviews": original,
        "empty_removed": original - len(cleaned),
        "duplicates_removed": len(cleaned) - len(unique),
        "final_reviews": len(unique),
    }
    print(
        f"  Prepared {meta['final_reviews']} reviews "
        f"(dropped {meta['empty_removed']} empty, "
        f"{meta['duplicates_removed']} duplicates)."
    )
    return unique, meta


_FEATURE_PATTERNS = [
    r"\bwould like\b", r"\bwish\b", r"\bplease add\b",
    r"\badd a\b", r"\badd an\b", r"\bneed a\b", r"\bneed an\b",
    r"\bshould add\b", r"\bshould have\b", r"\bmissing\b",
    r"\bwould be great\b", r"\bplease include\b", r"\bno way to\b",
    r"\bthere is no\b", r"\bcan't even\b", r"\bcannot even\b",
]


def is_feature_request(text: str) -> bool:
    tl = (text or "").lower()
    return any(re.search(p, tl) for p in _FEATURE_PATTERNS)
