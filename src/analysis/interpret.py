"""
LLM interpretation of embedding clusters.

Clusters are discovered from review embeddings (UMAP + HDBSCAN), not keywords.
This module only names and explains those clusters: theme, subthemes, need,
pain, root-cause hypothesis, and recommended action.
"""

import re

_BANNED_THEMES = {
    "other", "general", "product", "experience", "feedback",
    "user satisfaction", "product experience", "satisfaction",
    "praise", "issues", "mixed", "miscellaneous", "uncategorized",
    "positive experience", "positive feedback",
}

_BANNED_L1 = _BANNED_THEMES | {"app issues", "customer feedback", "user feedback"}


def interpret_clusters(cluster_summaries, scored, ranked_indices=None) -> bool:
    """
    Name each non-noise cluster from representative reviews.
    Returns True if at least one cluster was named by the LLM.
    """
    from .llm import groq_configured, call_groq, parse_llm_json

    if not groq_configured():
        return False

    non_noise = [c for c in cluster_summaries if not c.get("is_noise")]
    if not non_noise:
        return False

    by_cid = {}
    for r in scored:
        by_cid.setdefault(r.get("cluster_id"), []).append(r)

    used_names = set()
    named = 0
    for c in sorted(non_noise, key=lambda x: -int(x.get("review_count") or 0)):
        samples = _samples_for(c, scored, ranked_indices, by_cid)
        if not samples:
            continue
        try:
            meta = _interpret_one(c, samples, used_names, call_groq, parse_llm_json)
        except Exception as e:
            print(f"  LLM interpret failed for cluster {c['cluster_id']}: {e}", flush=True)
            continue
        if not meta:
            continue
        _apply_meta(c, meta, used_names)
        named += 1
        print(f"  Theme: {c['cluster_label']}  [L1: {(c.get('taxonomy') or {}).get('l1')}]", flush=True)

    if named:
        _assign_hierarchy(non_noise, call_groq, parse_llm_json)
    return named > 0


def _samples_for(cluster, scored, ranked_indices, by_cid, k=12) -> list[str]:
    cid = cluster["cluster_id"]
    texts = []
    if ranked_indices and cid in ranked_indices:
        for idx in ranked_indices[cid][:k]:
            if 0 <= idx < len(scored):
                t = re.sub(r"\s+", " ", scored[idx].get("text") or "").strip()
                if len(t) >= 18:
                    texts.append(t[:400])
    if len(texts) < 4:
        rows = sorted(
            by_cid.get(cid, []),
            key=lambda r: -(r.get("cluster_confidence") or 0),
        )
        seen = {t[:80].lower() for t in texts}
        for r in rows:
            t = re.sub(r"\s+", " ", r.get("text") or "").strip()
            if len(t) < 18 or t[:80].lower() in seen:
                continue
            texts.append(t[:400])
            seen.add(t[:80].lower())
            if len(texts) >= k:
                break
    return texts[:k]


def _interpret_one(cluster, samples, used_names, call_groq, parse_llm_json) -> dict | None:
    taken = ", ".join(sorted(used_names)) or "none"
    numbered = "\n".join(f"{i+1}. {t}" for i, t in enumerate(samples))
    prompt = f"""You are a senior customer-insights researcher analyzing app-store reviews.

Below are representative reviews from ONE semantic cluster (grouped by meaning, not keywords).

Identify what customers are ACTUALLY talking about.

Do not use generic labels such as: Other, General, Product, Experience, Feedback,
User Satisfaction, Product Experience, Praise, Issues.

Theme names already used (do not reuse): {taken}

Return valid JSON with exactly these fields:
{{
  "theme": "specific 3-8 word theme name",
  "l1": "product area such as Quality, App Performance, Checkout & Payments, Delivery & Fulfillment, Customer Support, Search & Discovery, Pricing, Login & Access",
  "subthemes": ["subtheme 1", "subtheme 2", "subtheme 3"],
  "description": "what customers are talking about",
  "customer_need": "what they are trying to accomplish",
  "pain_point": "main frustration, or empty if mostly positive",
  "positive_driver": "what they appreciate, or empty",
  "likely_root_cause": "hypothesis, clearly labelled as hypothesis, or Unknown",
  "recommended_action": "what product should consider doing"
}}

Rules:
- Base the analysis ONLY on these reviews. Do not invent facts.
- Keep the theme specific (e.g. "Slow loading during checkout", not "App" or "Experience").
- l1 must be a mutually exclusive product area, not a synonym of another cluster's l1 unless they truly share that area.

REVIEWS:
{numbered}"""

    raw = call_groq(prompt, max_tokens=900, json_mode=True)
    try:
        data = parse_llm_json(raw)
    except Exception:
        raw = call_groq(
            "Return ONLY valid JSON with keys theme, l1, subthemes, description, "
            "customer_need, pain_point, positive_driver, likely_root_cause, recommended_action.\n"
            + (raw or "")[:1500],
            max_tokens=800,
            json_mode=True,
        )
        data = parse_llm_json(raw)
    if not isinstance(data, dict):
        return None
    return data


def _apply_meta(cluster, meta, used_names) -> None:
    theme = _clean_name(meta.get("theme") or "")
    if not theme or _is_banned(theme):
        theme = _clean_name(meta.get("l1") or "") or f"Theme {cluster['cluster_id']}"
    theme = _uniquify(theme, used_names)
    used_names.add(theme.lower())

    l1 = _clean_name(meta.get("l1") or "")
    if not l1 or _is_banned(l1):
        l1 = theme

    subthemes = meta.get("subthemes") or []
    if not isinstance(subthemes, list):
        subthemes = [str(subthemes)]
    subthemes = [str(s).strip() for s in subthemes if str(s).strip()][:4]
    l2 = subthemes[0] if subthemes else l1

    cluster["cluster_label"] = theme
    cluster["description"] = str(meta.get("description") or "").strip()
    cluster["subthemes"] = subthemes
    cluster["customer_need"] = str(meta.get("customer_need") or "").strip()
    cluster["pain_point"] = str(meta.get("pain_point") or "").strip()
    cluster["positive_driver"] = str(meta.get("positive_driver") or "").strip()
    cluster["likely_root_cause"] = str(meta.get("likely_root_cause") or "").strip()
    cluster["recommended_action"] = str(meta.get("recommended_action") or "").strip()
    cluster["taxonomy"] = {
        "l1": l1,
        "l2": l2,
        "l3": theme,
        "theme": theme,
        "subtheme": "; ".join(subthemes) if subthemes else l2,
    }
    cluster["_llm_named"] = True


def _assign_hierarchy(clusters, call_groq, parse_llm_json) -> None:
    lines = []
    for c in clusters:
        tax = c.get("taxonomy") or {}
        lines.append(
            f"- id {c['cluster_id']}: theme=\"{c.get('cluster_label')}\" "
            f"current_l1=\"{tax.get('l1', '')}\" "
            f"need=\"{(c.get('customer_need') or '')[:80]}\""
        )
    prompt = f"""Group these review themes into mutually exclusive L1 product areas.

THEMES:
{chr(10).join(lines)}

Rules:
- Prefer specific areas: Quality, App Performance, Checkout & Payments, Delivery & Fulfillment, Customer Support, Search & Discovery, Pricing, Login & Access.
- Quality, App Performance, and Delivery & Fulfillment ARE different and may all appear.
- Do NOT use overlapping synonyms (User Satisfaction AND Product Experience).
- Do NOT use: Experience, General, Feedback, Praise, Issues, Other.
- Two themes may share an L1 only if they are truly the same product area with different sub-problems.

Return JSON:
{{"assignments": [{{"cluster_id": 0, "l1": "App Performance"}}]}}"""
    try:
        raw = call_groq(prompt, max_tokens=700, json_mode=True)
        data = parse_llm_json(raw)
        items = data.get("assignments") if isinstance(data, dict) else data
        if not isinstance(items, list):
            return
        by_id = {int(c["cluster_id"]): c for c in clusters}
        for item in items:
            try:
                cid = int(item.get("cluster_id"))
            except (TypeError, ValueError):
                continue
            c = by_id.get(cid)
            if not c:
                continue
            l1 = _clean_name(item.get("l1") or "")
            if not l1 or _is_banned(l1):
                continue
            tax = c.get("taxonomy") or {}
            tax["l1"] = l1
            if (tax.get("l2") or "").lower() == (c.get("cluster_label") or "").lower():
                tax["l2"] = l1
            c["taxonomy"] = tax
    except Exception as e:
        print(f"  LLM hierarchy pass failed ({e})", flush=True)


def _clean_name(name: str) -> str:
    name = re.sub(r"\s+", " ", str(name or "").strip())
    name = re.sub(r"^theme:\s*", "", name, flags=re.I)
    return name


def _is_banned(name: str) -> bool:
    key = re.sub(r"[^a-z]+", " ", (name or "").lower()).strip()
    return key in _BANNED_THEMES or key in _BANNED_L1


def _uniquify(name: str, used_lower: set) -> str:
    if name.lower() not in used_lower:
        return name
    n = 2
    while f"{name} {n}".lower() in used_lower:
        n += 1
    return f"{name} {n}"
