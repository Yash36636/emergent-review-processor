"""
LLM-backed PM summaries for negative vs churn-risk reviews.

Negative = what is broken or disliked.
Churn    = intent to leave, switch, cancel, or uninstall.
The two cards must use different quotes and different angles.
"""

import re
from collections import defaultdict

_LEAVE_HINTS = (
    "cancel", "switch", "uninstall", "never again", "going to", "competitor",
    "delete", "leaving", "not coming back", "alternative", "refund",
    "stop using", "moved to", "moving to", "worst app",
)

_QUOTE_NOISE = re.compile(r"\s+")


def sample_cluster_texts(scored, cid, k=8, max_len=300) -> list[str]:
    rows = [r for r in scored if r.get("cluster_id") == cid]
    rows.sort(key=lambda r: (
        not r.get("is_representative"),
        -len((r.get("text") or "").strip()),
    ))
    out = []
    seen = set()
    for r in rows:
        t = _QUOTE_NOISE.sub(" ", r.get("text") or "").strip()
        if len(t) < 18:
            continue
        key = t[:80].lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(t[:max_len])
        if len(out) >= k:
            break
    return out


def attach_cluster_insights(cluster_summaries, scored) -> bool:
    """Fill neg_insight / churn_insight on each non-noise cluster. Returns True if LLM ran."""
    from .llm import groq_configured, call_groq, parse_llm_json

    non_noise = [c for c in cluster_summaries if not c.get("is_noise")]
    by_cid = defaultdict(list)
    for r in scored:
        by_cid[r.get("cluster_id")].append(r)

    used_llm = False
    if groq_configured() and non_noise:
        try:
            used_llm = _llm_insights(non_noise, by_cid, call_groq, parse_llm_json)
        except Exception as e:
            print(f"  LLM insights failed ({e}), using heuristic summaries")
            used_llm = False

    for c in non_noise:
        cid = c["cluster_id"]
        reviews = by_cid.get(cid, [])
        neg = [r for r in reviews if (r.get("sentiment") or {}).get("label") == "Negative"]
        churn = [
            r for r in reviews
            if (r.get("churn_risk") or {}).get("label") in ("High", "Medium")
        ]
        c["neg_insight"] = _complete_insight(c.get("neg_insight"), "neg", neg, [])
        used = [q.lower() for q in (c.get("neg_insight") or {}).get("quotes") or []]
        c["churn_insight"] = _complete_insight(c.get("churn_insight"), "churn", churn, used)
        _dedupe_quote_cards(c)
        used = [q.lower() for q in (c.get("neg_insight") or {}).get("quotes") or []]
        if churn and not (c.get("churn_insight") or {}).get("quotes"):
            c["churn_insight"]["quotes"] = _pick_quotes(churn, "churn", used)

    for c in cluster_summaries:
        if c.get("is_noise"):
            c.setdefault("neg_insight", {"summary": "", "quotes": [], "source": "none"})
            c.setdefault("churn_insight", {"summary": "", "quotes": [], "source": "none"})
    return used_llm


def _llm_insights(clusters, by_cid, call_groq, parse_llm_json) -> bool:
    filled = 0
    for c in clusters:
        cid = c["cluster_id"]
        reviews = by_cid.get(cid, [])
        neg = [r for r in reviews if (r.get("sentiment") or {}).get("label") == "Negative"]
        churn = [
            r for r in reviews
            if (r.get("churn_risk") or {}).get("label") in ("High", "Medium")
        ]
        if not neg and not churn:
            continue
        heading = (c.get("taxonomy") or {}).get("theme") or c.get("cluster_label") or f"Cluster {cid}"
        prompt = f"""You are a product manager. Summarise this review theme.

THEME: {heading}

NEGATIVE REVIEWS ({len(neg)}):
{_format_samples(neg)}

CHURN-RISK REVIEWS ({len(churn)}):
{_format_samples(churn)}

Write two DIFFERENT briefs:
1) negative: what is broken or disliked. Do not talk about cancelling unless that is the complaint itself.
2) churn: why they will cancel, switch, uninstall, or never return.

Rules:
- 2-3 sentences each.
- Up to 2 short verbatim quotes per brief (trim to ~160 chars).
- The two briefs MUST NOT share the same quote.
- If churn reviews overlap with negative, still write a leave-intent angle and pick a different excerpt.
- If a list is empty, use empty string / empty array for that brief.

Return JSON:
{{"neg_summary": "...", "neg_quotes": ["..."], "churn_summary": "...", "churn_quotes": ["..."]}}"""
        try:
            raw = call_groq(prompt, max_tokens=1000, json_mode=True)
            try:
                item = parse_llm_json(raw)
            except Exception:
                print(f"  LLM insight JSON retry for {heading}: {raw[:180]!r}", flush=True)
                raw = call_groq(
                    "Return ONLY valid JSON with keys neg_summary, neg_quotes, churn_summary, churn_quotes.\n"
                    + (raw or "")[:1200],
                    max_tokens=800,
                    json_mode=True,
                )
                item = parse_llm_json(raw)
            if not isinstance(item, dict):
                continue
            c["neg_insight"] = {
                "summary": str(item.get("neg_summary") or "").strip(),
                "quotes": _clean_quotes(item.get("neg_quotes")),
                "source": "llm",
            }
            c["churn_insight"] = {
                "summary": str(item.get("churn_summary") or "").strip(),
                "quotes": _clean_quotes(item.get("churn_quotes")),
                "source": "llm",
            }
            filled += 1
            print(f"  LLM insight: {heading}", flush=True)
        except Exception as e:
            print(f"  LLM insight failed for {heading}: {e}", flush=True)
    return filled > 0


def _format_samples(reviews, k=4) -> str:
    ranked = sorted(reviews, key=_rank_review)
    lines = []
    seen = set()
    for r in ranked:
        t = _QUOTE_NOISE.sub(" ", r.get("text") or "").strip()
        if len(t) < 18:
            continue
        key = t[:70].lower()
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"  - {t[:280]}")
        if len(lines) >= k:
            break
    return "\n".join(lines) if lines else "  - (none)"


def _rank_review(r):
    churn = (r.get("churn_risk") or {}).get("score") or 0
    sev = (r.get("severity") or {}).get("score") or 0
    sent = (r.get("sentiment") or {}).get("compound") or 0
    return -(churn + sev / 10 - sent)


def _clean_quotes(raw) -> list[str]:
    if not isinstance(raw, list):
        return []
    out, seen = [], set()
    for q in raw:
        t = _QUOTE_NOISE.sub(" ", str(q or "")).strip().strip('"“”')
        if len(t) < 20:
            continue
        if t.lower() in seen:
            continue
        seen.add(t.lower())
        if len(t) > 180:
            t = t[:177] + "…"
        out.append(t)
        if len(out) >= 2:
            break
    return out


def _complete_insight(existing, kind, reviews, exclude_lower) -> dict:
    heur = _heuristic_insight(kind, reviews, exclude_lower)
    if not existing:
        return heur
    summary = str(existing.get("summary") or "").strip() or heur["summary"]
    quotes = existing.get("quotes") or heur["quotes"]
    source = existing.get("source") or heur["source"]
    if quotes and existing.get("source") == "llm":
        source = "llm"
    return {"summary": summary, "quotes": quotes, "source": source}


def _heuristic_insight(kind: str, reviews: list, exclude_lower: list) -> dict:
    n = len(reviews)
    if n == 0:
        return {"summary": "", "quotes": [], "source": "none"}

    quotes = _pick_quotes(reviews, kind, exclude_lower)
    if kind == "churn":
        summary = (
            f"{n} customer{'s' if n != 1 else ''} in this theme signal they will cancel, "
            "switch, or stop using the product. The leave-intent is distinct from general complaints."
        )
    else:
        summary = (
            f"{n} negative review{'s' if n != 1 else ''} in this theme. "
            "These are the problems people are hitting — not the same as churn intent."
        )
    return {"summary": summary, "quotes": quotes, "source": "heuristic"}


def _pick_quotes(reviews, kind, exclude_lower, n=2) -> list[str]:
    ranked = sorted(reviews, key=_rank_review)
    if kind == "churn":
        ranked = sorted(
            reviews,
            key=lambda r: (
                not _has_leave(r.get("text") or ""),
                -((r.get("churn_risk") or {}).get("score") or 0),
            ),
        )
    out = []
    seen = set(exclude_lower or [])
    for r in ranked:
        t = _QUOTE_NOISE.sub(" ", r.get("text") or "").strip()
        if len(t) < 24:
            continue
        key = t[:80].lower()
        if key in seen or t.lower() in seen:
            continue
        seen.add(key)
        if len(t) > 160:
            t = t[:157] + "…"
        out.append(t)
        if len(out) >= n:
            break
    if not out and reviews:
        for r in ranked:
            t = _QUOTE_NOISE.sub(" ", r.get("text") or "").strip()
            if len(t) < 20:
                continue
            if kind == "churn":
                t = _leave_excerpt(t) or t
            if len(t) > 160:
                t = t[:157] + "…"
            out.append(t)
            break
    return out


def _leave_excerpt(text: str) -> str:
    parts = re.split(r"(?<=[.!?])\s+", text)
    for p in parts:
        if _has_leave(p):
            return p.strip()
    return text


def _has_leave(text: str) -> bool:
    tl = text.lower()
    return any(h in tl for h in _LEAVE_HINTS)


def _dedupe_quote_cards(cluster) -> None:
    neg = cluster.get("neg_insight") or {}
    churn = cluster.get("churn_insight") or {}
    neg_q = list(neg.get("quotes") or [])
    churn_q = list(churn.get("quotes") or [])
    if not neg_q or not churn_q:
        return
    neg_keys = {q[:80].lower() for q in neg_q}
    churn["quotes"] = [q for q in churn_q if q[:80].lower() not in neg_keys]
    cluster["churn_insight"] = churn
