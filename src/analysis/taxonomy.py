"""
Taxonomy for review clusters.

LLM (Groq) names clusters into distinct product areas such as Quality, App,
and Experience. Without a key, keyword scoring is used. Overlapping synonym
buckets like "User Satisfaction" vs "Product Experience" are never emitted.
"""

import json
import os
import re
from pathlib import Path

TAXONOMY_HISTORY_FILE = "taxonomy_history.json"

_GENERIC_L1 = {
    "user satisfaction", "product experience", "user feedback",
    "app issues", "general problems", "customer feedback",
    "satisfaction", "uncategorized", "praise", "issues", "mixed",
    "general", "feedback",
}

_HEADING_NOISE = {
    "review", "reviews", "helpful", "people", "found", "star", "stars",
    "app", "apps", "use", "used",
}

# Highest-score topic wins so Quality / App / Experience can coexist.
_TOPIC_L1 = [
    ("Quality", (
        "quality", "taste", "fresh", "stale", "packaging", "damaged",
        "expired", "food", "spoiled", "product quality", "poor quality",
        "bad quality", "item quality",
    )),
    ("App", (
        "crash", "lag", "freeze", "bug", "glitch", "slow", "loading",
        "blank", "ui", "login", "update", "interface", "screen",
        "not loading", "force close", "performance",
    )),
    ("Experience", (
        "delivery", "delivered", "shipping", "driver", "service",
        "staff", "late", "customer service", "first experience",
        "terrible experience", "bad experience",
    )),
    ("Checkout & Payments", (
        "pay", "payment", "checkout", "card", "upi", "wallet", "cod",
        "refund", "charge", "billing", "credit", "price", "cost", "subscription",
    )),
    ("Customer Support", (
        "support", "ticket", "reply", "response", "chatbot", "unresponsive",
        "help centre", "help center",
    )),
    ("Search & Discovery", (
        "search", "filter", "wishlist", "sort", "discover", "category",
    )),
    ("Login & Access", (
        "sign in", "signin", "auth", "network", "password", "otp",
    )),
]


def load_taxonomy_history(path=TAXONOMY_HISTORY_FILE):
    """Load previous taxonomy snapshots from disk."""
    p = Path(path)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_taxonomy_history(history, path=TAXONOMY_HISTORY_FILE):
    """Save taxonomy snapshot to disk for future runs."""
    try:
        Path(path).write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception as e:
        print(f"  Warning: could not save taxonomy history: {e}")


def _cluster_blob(cluster) -> str:
    kw = " ".join(cluster.get("top_keywords") or [])
    return f"{cluster.get('cluster_label', '')} {kw}".lower()


def _topic_l1(blob: str) -> str | None:
    best, best_hits = None, 0
    for l1, keys in _TOPIC_L1:
        hits = sum(1 for k in keys if k in blob)
        if hits > best_hits:
            best_hits = hits
            best = l1
    return best if best_hits > 0 else None


def _fallback_l1(cluster) -> str:
    topic = _topic_l1(_cluster_blob(cluster))
    if topic:
        return topic
    for k in cluster.get("top_keywords") or []:
        if k and k.lower() not in _HEADING_NOISE and len(k) > 2:
            return k.title()
    return "Other"


def generate_l1_vocabulary(cluster_summaries, previous_vocab=None):
    """
    Propose distinct L1 labels. Skips Groq unless GROQ_API_KEY is set.
    Never returns both 'User Satisfaction' and 'Product Experience'.
    """
    if os.environ.get("GROQ_API_KEY", "").strip() and cluster_summaries:
        vocab = _llm_l1_vocabulary(cluster_summaries, previous_vocab)
        if vocab:
            cleaned = _dedupe_l1_names(vocab)
            if cleaned:
                print(f"  LLM generated L1 vocabulary: {cleaned}")
                return cleaned

    return _fallback_vocab_from_keywords(cluster_summaries)


def _llm_l1_vocabulary(cluster_summaries, previous_vocab=None):
    cluster_lines = []
    for c in cluster_summaries:
        kw = c.get("top_keywords", [])[:5]
        cluster_lines.append(
            f"- {c.get('cluster_label', '?')}: {c.get('review_count', 0)} reviews, "
            f"sentiment {c.get('avg_sentiment', 0):.2f}, "
            f"keywords: {', '.join(kw) if kw else 'none'}"
        )

    evolution_block = ""
    useful_prev = [v for v in (previous_vocab or []) if v.lower() not in _GENERIC_L1]
    if useful_prev:
        vocab_list = "\n".join(f"  - {v}" for v in useful_prev)
        evolution_block = f"""
PREVIOUS VOCABULARY (from last run - evolve, don't discard):
{vocab_list}
"""

    cluster_block = "\n".join(cluster_lines)
    prompt = f"""You are a senior product analyst building a taxonomy for user reviews.

CLUSTER SUMMARIES:
{cluster_block}
{evolution_block}
Generate 2-5 DISTINCT L1 area labels that categorise the clusters.
Rules:
- Prefer Quality, App, and Experience when those topics are present — they are different areas, not synonyms.
- Labels must be mutually exclusive product areas (e.g. Quality, App, Experience, Payments, Support).
- Do NOT create overlapping labels like "User Satisfaction" AND "Product Experience".
- Do NOT use: User Satisfaction, Product Experience, General, Satisfaction, Feedback, Praise, Issues.
- Do NOT collapse every positive cluster into one bucket.

Return ONLY valid JSON:
{{"labels": ["Label One", "Label Two"]}}"""

    try:
        from .llm import call_groq, parse_llm_json
        raw = call_groq(prompt, max_tokens=300, json_mode=True)
        data = parse_llm_json(raw)
        vocab = data.get("labels") if isinstance(data, dict) else data
        if isinstance(vocab, list) and len(vocab) >= 1:
            return [str(v).strip() for v in vocab if str(v).strip()]
    except Exception as e:
        print(f"  LLM L1 vocab failed ({e}), using keyword fallback")
    return None


def _dedupe_l1_names(vocab: list[str]) -> list[str]:
    """Drop near-duplicate L1 names (User Satisfaction vs Product Experience)."""
    out = []
    seen = set()
    for v in vocab:
        key = re.sub(r"[^a-z]+", " ", v.lower()).strip()
        if key in _GENERIC_L1:
            continue
        if "satisf" in key and any("product experience" in s or s == "user satisfaction" for s in seen):
            continue
        if key in {"product experience", "user satisfaction"} and any("satisf" in s for s in seen):
            continue
        if key in seen:
            continue
        seen.add(key)
        out.append(v)
    return out


def _fallback_vocab_from_keywords(cluster_summaries):
    """One L1 per distinct topic. Quality / App / Experience may all appear."""
    vocab = []
    for c in cluster_summaries:
        l1 = _fallback_l1(c)
        if l1 not in vocab:
            vocab.append(l1)
    if not vocab:
        vocab = ["Other"]
    print(f"  Fallback L1 vocabulary: {vocab}")
    return vocab


def assign_l1_globally(cluster_summaries, previous_vocab=None):
    """
    Generate L1 vocabulary, then assign each cluster to the best L1 label.
    Returns dict mapping cluster_id -> L1 label.
    """
    vocab = generate_l1_vocabulary(cluster_summaries, previous_vocab)
    result = {}
    for c in cluster_summaries:
        cid = c.get("cluster_id", -1)
        blob = _cluster_blob(c)
        topic = _topic_l1(blob)
        if topic and topic in vocab:
            result[cid] = topic
            continue
        assigned = vocab[0]
        for v in vocab:
            v_words = {w.lower() for w in v.split() if len(w) > 2}
            if any(w in blob for w in v_words):
                assigned = v
                break
        if topic:
            assigned = topic
        result[cid] = assigned
    return result, vocab


def llm_assign_taxonomies(cluster_summaries, scored_reviews) -> bool:
    """Name each cluster with Groq. Returns True if applied."""
    from .llm import groq_configured, call_groq, parse_llm_json
    from .insights import sample_cluster_texts

    if not groq_configured():
        return False
    non_noise = [c for c in cluster_summaries if not c.get("is_noise")]
    if not non_noise:
        return False

    blocks = []
    for c in non_noise:
        samples = sample_cluster_texts(scored_reviews, c["cluster_id"], k=5, max_len=220)
        sample_txt = "\n".join(f"    - {t}" for t in samples) or "    - (none)"
        kw = ", ".join((c.get("top_keywords") or [])[:6]) or "none"
        blocks.append(
            f"CLUSTER {c['cluster_id']} ({c['review_count']} reviews, "
            f"sentiment {float(c.get('avg_sentiment') or 0):.2f}, keywords: {kw}):\n{sample_txt}"
        )

    prompt = f"""You are a product analyst grouping customer reviews into DISTINCT themes.

CLUSTERS:
{chr(10).join(blocks)}

Assign each cluster:
- heading: specific 2-5 word theme name, unique across clusters
- l1: one of Quality, App, Experience, Checkout & Payments, Customer Support, Search & Discovery, Login & Access — or another specific product area if those do not fit
- l2: a tighter sub-area (not the same as l1; not Satisfaction, General, or Feedback)
- subtheme: one sentence

Rules:
- Quality, App, and Experience ARE different topics and SHOULD be used together when the reviews support them.
- Quality = product / order / food / item quality.
- App = crashes, bugs, UI, performance, login, updates.
- Experience = delivery, service, support, overall journey.
- Do NOT create overlapping synonym buckets (User Satisfaction AND Product Experience).
- Do NOT dump everything into Praise, Issues, or one giant Experience bucket.
- If two clusters are about different things they MUST get different L1s and different headings.

Return JSON:
{{"clusters": [{{"cluster_id": 0, "heading": "...", "l1": "...", "l2": "...", "subtheme": "..."}}]}}"""

    try:
        raw = call_groq(prompt, max_tokens=1200, json_mode=True)
        data = parse_llm_json(raw)
        items = data.get("clusters") if isinstance(data, dict) else data
        if not isinstance(items, list) or not items:
            return False
    except Exception as e:
        print(f"  LLM cluster naming failed ({e})")
        return False

    used = set()
    by_id = {int(c["cluster_id"]): c for c in non_noise}
    applied = 0
    for item in items:
        try:
            cid = int(item.get("cluster_id"))
        except (TypeError, ValueError):
            continue
        c = by_id.get(cid)
        if not c:
            continue
        heading = _clean_cluster_label(str(item.get("heading") or "").strip())
        l1 = _remap_generic_l1(str(item.get("l1") or "").strip(), c) or _fallback_l1(c)
        l2 = str(item.get("l2") or l1).strip() or l1
        if not heading or _is_generic_cluster_name(heading):
            heading = l1
        heading = _uniquify(heading, used)
        used.add(heading.lower())
        if _is_generic_level(l2) or l2.lower() == l1.lower():
            l2 = heading if heading.lower() != l1.lower() else l1
        c["cluster_label"] = heading
        c["taxonomy"] = {
            "l1": l1,
            "l2": l2,
            "l3": heading,
            "theme": heading,
            "subtheme": str(item.get("subtheme") or heading).strip(),
        }
        c["_llm_named"] = True
        applied += 1
        print(f"  LLM theme: {heading}  [L1: {l1}]")
    return applied > 0


def _remap_generic_l1(l1: str, cluster) -> str:
    key = re.sub(r"[^a-z]+", " ", (l1 or "").lower()).strip()
    if key in _GENERIC_L1 or key in {"user satisfaction", "product experience"}:
        return _fallback_l1(cluster)
    return l1


def _uniquify(heading: str, used_lower: set) -> str:
    if heading.lower() not in used_lower:
        return heading
    n = 2
    while f"{heading} {n}".lower() in used_lower:
        n += 1
    return f"{heading} {n}"


def generate_cluster_taxonomy(cluster_label, keywords, avg_sentiment, review_count, l1_label, used_themes=None):
    """
    Generate L2/L3/theme/subtheme for a single cluster.
    L3 is always the cluster's own name so the tree does not invent
    duplicate 'Positive Feedback' rows.
    """
    return _fallback_taxonomy(cluster_label, avg_sentiment, l1_label, keywords)


def _clean_cluster_label(cluster_label: str) -> str:
    label = (cluster_label or "").strip()
    label = re.sub(r"^theme:\s*", "", label, flags=re.I).strip()
    return label or cluster_label or "Theme"


def _is_generic_level(name: str) -> bool:
    n = re.sub(r"[^a-z]+", " ", (name or "").lower()).strip()
    return n in _GENERIC_L1 or n in {
        "general", "positive feedback", "negative feedback",
        "miscellaneous", "mixed", "other",
    }


def _l2_from_cluster(cluster_label, keywords, avg_sentiment, l1_label) -> str:
    clean = _clean_cluster_label(cluster_label)
    low = clean.lower()
    generic_cluster = any(p in low for p in (
        "positive experience", "general positive", "general negative",
        "miscellaneous", "positive / short", "vague",
    ))
    if generic_cluster:
        usable = [k for k in (keywords or []) if k and k.lower() not in _HEADING_NOISE]
        if usable:
            return " / ".join(usable[:2]).title()
        return l1_label or "Theme"
    if " & " in clean:
        return clean.split(" & ")[0].strip()
    if " / " in clean:
        return clean.split(" / ")[0].strip()
    return clean


def _fallback_taxonomy(cluster_label, avg_sentiment, l1_label, keywords=None):
    """Use the cluster's own name as L3. Never emit Satisfaction / Positive Feedback."""
    keywords = keywords or []
    l3 = _clean_cluster_label(cluster_label)
    l2 = _l2_from_cluster(cluster_label, keywords, avg_sentiment, l1_label)
    if l2.lower() == l3.lower():
        l2 = l1_label
    return {
        "l1": l1_label,
        "l2": l2,
        "l3": l3,
        "theme": l3,
        "subtheme": l3,
    }


def normalize_cluster_taxonomies(cluster_summaries: list[dict]) -> None:
    """In-place: remap overlapping synonym L1s. Do not collapse everything into Praise."""
    non_noise = [c for c in cluster_summaries if not c.get("is_noise")]
    if not non_noise:
        return

    for c in non_noise:
        tax = c.get("taxonomy") or {}
        l1 = tax.get("l1") or _fallback_l1(c)
        if l1.lower() in _GENERIC_L1 or l1.lower() in ("user satisfaction", "product experience"):
            l1 = _fallback_l1(c)
        tax["l1"] = l1
        if _is_generic_level(tax.get("l2", "")):
            tax["l2"] = _l2_from_cluster(
                c.get("cluster_label", ""),
                c.get("top_keywords") or [],
                c.get("avg_sentiment") or 0,
                l1,
            )
        tax["l3"] = _clean_cluster_label(tax.get("l3") or c.get("cluster_label", ""))
        tax["theme"] = tax.get("theme") or tax["l3"]
        c["taxonomy"] = tax


def _is_generic_cluster_name(name: str) -> bool:
    n = re.sub(r"[^a-z0-9]+", " ", (name or "").lower()).strip()
    return (
        n in _GENERIC_L1
        or n.startswith("theme ")
        or n.startswith("general ")
        or n in {
            "positive experience", "positive feedback", "short praise",
            "miscellaneous", "unspecified", "vague complaints",
            "general positive short", "general negative vague",
        }
    )


def unique_heading(cluster_label, keywords, l1_label, used) -> str:
    """One clear, unique heading for a cluster. Prefer L1 over noisy TF-IDF words."""
    raw = _clean_cluster_label(cluster_label)
    if _is_generic_cluster_name(raw):
        heading = l1_label if l1_label and l1_label.lower() not in _GENERIC_L1 else ""
        if not heading:
            kws = [
                k.strip() for k in (keywords or [])
                if k and len(k) > 2 and k.lower() not in _HEADING_NOISE
            ][:2]
            heading = " & ".join(k.title() for k in kws) if kws else (l1_label or "Theme")
    else:
        heading = re.sub(r"[,/]+", " & ", raw)
        heading = re.sub(r"\s+", " ", heading).strip()
    heading = heading.strip(" &") or (l1_label or "Theme")

    used_lower = {u.lower() for u in used}
    if heading.lower() not in used_lower:
        return heading
    extras = [
        k.title() for k in (keywords or [])
        if k and k.lower() not in _HEADING_NOISE
    ]
    for extra in extras:
        candidate = f"{heading} · {extra}"
        if candidate.lower() not in used_lower:
            return candidate
    n = 2
    while f"{heading} {n}".lower() in used_lower:
        n += 1
    return f"{heading} {n}"


def apply_unique_headings(cluster_summaries: list[dict]) -> None:
    """Set cluster_label, taxonomy.l3, and taxonomy.theme to the same unique heading."""
    used: list[str] = []
    ranked = sorted(
        [c for c in cluster_summaries if not c.get("is_noise")],
        key=lambda c: -int(c.get("review_count") or 0),
    )
    for c in ranked:
        tax = c.get("taxonomy") or {}
        heading = unique_heading(
            c.get("cluster_label", ""),
            c.get("top_keywords") or [],
            tax.get("l1") or "Theme",
            used,
        )
        c["cluster_label"] = heading
        tax["l3"] = heading
        tax["theme"] = heading
        if _is_generic_level(tax.get("l2", "")) or tax.get("l2", "").lower() == tax.get("l1", "").lower():
            tax["l2"] = heading if heading.lower() != (tax.get("l1") or "").lower() else (tax.get("l1") or heading)
        c["taxonomy"] = tax
        used.append(heading)
        print(f"  Heading: {heading}  [L1: {tax.get('l1')}]")


def assign_taxonomy(cluster_label, avg_sentiment=0.0):
    """
    Backward-compatible function for single-cluster taxonomy assignment.
    """
    dummy = {"cluster_label": cluster_label, "avg_sentiment": avg_sentiment, "top_keywords": []}
    l1 = _fallback_l1(dummy)
    return _fallback_taxonomy(cluster_label, avg_sentiment, l1, [])
