"""
Scoring functions for individual reviews.

Four independent scores are computed per review:
  - Sentiment     : VADER compound score + label (Positive / Neutral / Negative)
  - Severity      : Weighted keyword scan → 0–1 score + Critical/High/Medium/Low label
  - Actionability : Feature specificity + quantities + improvement phrases → 0–1 score
  - Churn Risk    : Signals of user intent to cancel or switch → score + None/Low/Medium/High
"""

import re


# ── Sentiment ─────────────────────────────────────────────────────────────────

_VADER_ANALYZER = None
_VADER_FAILED = False


def _get_vader_analyzer():
    global _VADER_ANALYZER, _VADER_FAILED
    if _VADER_FAILED:
        return None
    if _VADER_ANALYZER is None:
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            _VADER_ANALYZER = SentimentIntensityAnalyzer()
        except (MemoryError, OSError) as e:
            _VADER_FAILED = True
            import warnings
            warnings.warn(f"VADER failed to load ({e}). Using rule-based fallback.")
            return None
    return _VADER_ANALYZER


def _fallback_sentiment(text: str) -> dict:
    tl = text.lower()
    pos = sum(1 for w in ("great", "love", "awesome", "perfect", "good", "nice", "amazing", "excellent") if w in tl)
    neg = sum(1 for w in ("bad", "terrible", "awful", "sucks", "garbage", "scam", "worst", "hate") if w in tl)
    c = 0.0
    if pos > neg:
        c = min(0.5 + (pos - neg) * 0.1, 1.0)
    elif neg > pos:
        c = max(-0.5 - (neg - pos) * 0.1, -1.0)
    return {
        "compound":       round(c, 4),
        "positive_ratio": round(max(0, c), 4) if c > 0 else 0,
        "negative_ratio": round(max(0, -c), 4) if c < 0 else 0,
        "neutral_ratio":  round(1 - abs(c), 4) if abs(c) < 1 else 0,
        "label":          "Positive" if c >= 0.05 else ("Negative" if c <= -0.05 else "Neutral"),
    }


def score_sentiment(text: str) -> dict:
    analyzer = _get_vader_analyzer()
    if analyzer is not None:
        try:
            scores = analyzer.polarity_scores(text)
            compound = scores["compound"]
            return {
                "compound":       round(compound, 4),
                "positive_ratio": round(scores["pos"], 4),
                "negative_ratio": round(scores["neg"], 4),
                "neutral_ratio":  round(scores["neu"], 4),
                "label":          "Positive" if compound >= 0.05 else ("Negative" if compound <= -0.05 else "Neutral"),
            }
        except MemoryError:
            pass
    return _fallback_sentiment(text)


# ── Severity ──────────────────────────────────────────────────────────────────

_SEVERITY_SIGNALS = {
    "critical": {
        "keywords": [
            "scam", "scammed", "fraud", "stole", "stolen", "lost money",
            "lost all data", "data breach", "data loss", "security issue",
            "account hacked", "unauthorized charge", "charged twice",
            "completely broken", "not working at all", "app crashes constantly",
        ],
        "weight": 1.0,
    },
    "high": {
        "keywords": [
            "doesn't work", "does not work", "broken", "buggy", "crashes",
            "useless", "garbage", "terrible", "awful", "worst", "horrible",
            "waste of money", "waste of time", "not worth", "never works",
            "keeps crashing", "always fails", "lost", "disappeared", "gone",
        ],
        "weight": 0.6,
    },
    "medium": {
        "keywords": [
            "slow", "laggy", "expensive", "too expensive", "overpriced",
            "confusing", "hard to use", "frustrating", "annoying", "glitch",
            "bug", "error", "not working properly", "keeps freezing",
            "improvement needed", "needs work",
        ],
        "weight": 0.3,
    },
    "low": {
        "keywords": ["bad", "not good", "ok", "average", "boring", "meh"],
        "weight": 0.1,
    },
}


def score_severity(text: str) -> dict:
    text_lower      = text.lower()
    raw_score       = 0.0
    matched_signals = []

    for tier, config in _SEVERITY_SIGNALS.items():
        for kw in config["keywords"]:
            if kw in text_lower:
                raw_score += config["weight"]
                matched_signals.append({"keyword": kw, "tier": tier, "weight": config["weight"]})

    normalized = min(round(raw_score, 4), 1.0)

    if normalized >= 0.8:
        label = "Critical"
    elif normalized >= 0.4:
        label = "High"
    elif normalized >= 0.15:
        label = "Medium"
    else:
        label = "Low"

    return {"score": normalized, "label": label, "matched_signals": matched_signals}


# ── Actionability ─────────────────────────────────────────────────────────────

_ACTIONABILITY_SIGNALS = {
    "specific_feature": [
        "login", "sign in", "sign up", "onboarding", "payment", "checkout",
        "billing", "subscription", "notification", "search", "filter",
        "export", "import", "sync", "upload", "download", "api",
        "dashboard", "report", "analytics", "settings", "profile",
        "customer support", "help center", "dark mode", "offline mode",
    ],
    "quantified": [
        r"\$\d+", r"\d+\s*(?:times|days|hours|minutes|weeks|months)",
        r"\d+\s*(?:users|reviews|items|records|files)",
    ],
    "suggests_improvement": [
        "please add", "please fix", "please improve", "should be", "needs to",
        "would be better", "would be great", "wish it had", "feature request",
        "can you add", "it would help", "improvement", "suggest",
    ],
    "vague_noise": [
        r"^(ok|nice|bad|good|awesome|sucks?|great|fine|okay|meh|nope)\.?$",
    ],
}


def score_actionability(text: str) -> dict:
    text_lower    = text.lower().strip()
    score         = 0.0
    signals_found = []

    for pattern in _ACTIONABILITY_SIGNALS["vague_noise"]:
        if re.match(pattern, text_lower):
            return {"score": 0.0, "label": "Not actionable", "signals": ["vague_single_word"]}

    for kw in _ACTIONABILITY_SIGNALS["specific_feature"]:
        if kw in text_lower:
            score += 0.25
            signals_found.append(kw)

    for pattern in _ACTIONABILITY_SIGNALS["quantified"]:
        if re.search(pattern, text_lower):
            score += 0.3
            signals_found.append(f"quantified:{pattern}")

    for phrase in _ACTIONABILITY_SIGNALS["suggests_improvement"]:
        if phrase in text_lower:
            score += 0.2
            signals_found.append(phrase)

    word_count = len(text.split())
    if word_count > 30:
        score += 0.2
    elif word_count > 10:
        score += 0.1

    normalized = min(round(score, 4), 1.0)

    if normalized >= 0.6:
        label = "Highly actionable"
    elif normalized >= 0.3:
        label = "Actionable"
    elif normalized > 0.0:
        label = "Low actionability"
    else:
        label = "Not actionable"

    return {"score": normalized, "label": label, "signals": list(set(signals_found))}


# ── Churn Risk ────────────────────────────────────────────────────────────────

_CHURN_SIGNALS = {
    "high": [
        "cancel my subscription", "cancelled my subscription", "cancellation",
        "uninstalled", "deleted the app", "switching to", "switched to",
        "moved to", "moving to", "refund", "delete my account",
        "closed my account", "requesting a refund", "chargebacking",
    ],
    "medium": [
        "cancel", "alternative", "alternatives", "competitor",
        "giving up", "give up", "no longer using", "stop using",
        "last time", "leaving", "not coming back", "disappointed",
        "never again", "looking for another", "found a better",
    ],
    "low": [
        "thinking of cancelling", "considering alternatives",
        "might switch", "probably uninstall", "looking for alternatives",
        "trying other options",
    ],
}


def score_churn_risk(text: str) -> dict:
    """
    Detect signals of intent to cancel, switch, or leave.
    Returns a score 0–1 and label: None / Low / Medium / High.
    """
    tl = text.lower()
    score = 0.0
    matched = []
    weights = {"high": 1.0, "medium": 0.5, "low": 0.25}

    for tier, kws in _CHURN_SIGNALS.items():
        for kw in kws:
            if kw in tl:
                score += weights[tier]
                matched.append(kw)

    score = min(score, 1.0)
    if score >= 0.7:
        label = "High"
    elif score >= 0.3:
        label = "Medium"
    elif score > 0:
        label = "Low"
    else:
        label = "None"

    return {"score": round(score, 3), "label": label, "signals": matched[:3]}
