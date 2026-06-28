"""
Universal parsers for CSV, JSON, and plain-text review inputs.

All return list[tuple(name, date, text)] — same format as the docx/xlsx parsers.
"""

import csv
import json
import re
from pathlib import Path


_NAME_HINTS = {"reviewer", "name", "user", "author", "username", "user_name", "customer"}
_DATE_HINTS = {"date", "time", "timestamp", "review_date", "created", "posted", "submitted", "created_at", "reviewed_on"}
_TEXT_HINTS = {"review text", "review_text", "text", "review", "comment", "feedback",
               "body", "content", "description", "message", "opinion", "response"}


def _find_col(headers: list[str], hints: set[str]) -> str | None:
    lower = [h.lower().strip() for h in headers]
    for i, h in enumerate(lower):
        if h in hints:
            return headers[i]
    for i, h in enumerate(lower):
        if any(hint in h for hint in hints):
            return headers[i]
    return None


def parse_csv_reviews(path: str) -> list[tuple[str, str, str]]:
    """Parse a CSV file. Auto-detects name / date / text columns."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, encoding="utf-8-sig", errors="replace") as f:
        sample = f.read(4096)

    dialect = csv.Sniffer().sniff(sample, delimiters=",\t;|") if sample.strip() else csv.excel

    with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
        reader = csv.DictReader(f, dialect=dialect)
        rows = list(reader)

    if not rows:
        return []

    headers = list(rows[0].keys())
    name_col = _find_col(headers, _NAME_HINTS)
    date_col = _find_col(headers, _DATE_HINTS)
    text_col = _find_col(headers, _TEXT_HINTS)

    if text_col is None:
        # Fall back to the longest-valued column
        candidates = [h for h in headers if h not in (name_col, date_col)]
        if candidates:
            text_col = max(
                candidates,
                key=lambda h: sum(len(str(r.get(h, ""))) for r in rows[:20]),
            )

    if text_col is None:
        return []

    reviews = []
    for row in rows:
        text = str(row.get(text_col, "")).strip()
        if not text or text.lower() in ("none", "nan", "null", ""):
            continue
        name = str(row.get(name_col, "Unknown")).strip() if name_col else "Unknown"
        date = str(row.get(date_col, "Unknown")).strip() if date_col else "Unknown"
        if name.lower() in ("none", "nan", "null", ""):
            name = "Unknown"
        if date.lower() in ("none", "nan", "null", ""):
            date = "Unknown"
        reviews.append((name, date, text))

    return reviews


def parse_json_reviews(path: str) -> list[tuple[str, str, str]]:
    """Parse a JSON file. Expects a list of objects with text/review/feedback keys."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        # Try common wrappers: {"reviews": [...], "data": [...], "items": [...]}
        for key in ("reviews", "data", "items", "results", "feedback"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            data = list(data.values())

    if not isinstance(data, list) or not data:
        return []

    first = data[0] if isinstance(data[0], dict) else {}
    headers = list(first.keys()) if first else []
    name_col = _find_col(headers, _NAME_HINTS)
    date_col = _find_col(headers, _DATE_HINTS)
    text_col = _find_col(headers, _TEXT_HINTS)

    reviews = []
    for item in data:
        if isinstance(item, str):
            # Plain string list
            if item.strip():
                reviews.append(("Unknown", "Unknown", item.strip()))
            continue
        if not isinstance(item, dict):
            continue
        text = str(item.get(text_col, "")).strip() if text_col else ""
        if not text or text.lower() in ("none", "nan", "null", ""):
            continue
        name = str(item.get(name_col, "Unknown")).strip() if name_col else "Unknown"
        date = str(item.get(date_col, "Unknown")).strip() if date_col else "Unknown"
        reviews.append((name, date, text))

    return reviews


def parse_text_reviews(text: str) -> list[tuple[str, str, str]]:
    """
    Parse plain text feedback. Each paragraph (blank-line separated) becomes
    one review. Lines within a paragraph are joined. Very short paragraphs
    (< 15 chars) are skipped.
    """
    paragraphs = re.split(r"\n{2,}", text.strip())
    reviews = []
    for i, para in enumerate(paragraphs, 1):
        body = " ".join(line.strip() for line in para.splitlines() if line.strip())
        if len(body) < 15:
            continue
        reviews.append((f"Reviewer {i}", "Unknown", body))
    return reviews


def parse_text_file(path: str) -> list[tuple[str, str, str]]:
    """Read a .txt file and parse it as plain text."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return parse_text_reviews(p.read_text(encoding="utf-8", errors="replace"))
