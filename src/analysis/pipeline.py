"""
End-to-end embedding-based review analysis pipeline.

Reviews → clean/dedupe → sentiment → embeddings → UMAP → HDBSCAN
→ representative reviews → LLM theme naming → hierarchical L1
→ sentiment × theme → pain points / root causes / opportunities
→ prioritization → Excel.
"""

import json
from collections import defaultdict

import numpy as np

from .scoring    import score_sentiment, score_severity, score_actionability, score_churn_risk
from .embedding  import embed_texts, reduce_dimensions
from .clustering import (
    cluster_embeddings, compute_confidence,
    find_representatives, ranked_representatives,
)
from .labelling  import label_clusters
from .signals    import extract_cluster_signals
from .phrases    import extract_cluster_phrases
from .taxonomy   import (
    assign_taxonomy, assign_l1_globally, generate_cluster_taxonomy,
    load_taxonomy_history, save_taxonomy_history,
    normalize_cluster_taxonomies, apply_unique_headings,
)
from .interpret  import interpret_clusters
from .insights   import attach_cluster_insights
from .llm        import groq_configured
from .prepare    import prepare_reviews, is_feature_request


def run_pipeline(reviews: list[dict], output_path: str) -> dict:
    """
    Run the full clustering & scoring pipeline.

    Args:
        reviews:     List of dicts with at minimum keys: id, name, date, text.
        output_path: File path for the JSON output.

    Returns:
        The complete output dict (also written to output_path).
    """
    _sep()
    print("EMBEDDING-BASED VOC PIPELINE")
    _sep()

    _step(1, "Cleaning and deduplicating")
    reviews, prep_meta = prepare_reviews(reviews)
    if not reviews:
        raise ValueError("No reviews left after cleaning.")

    texts = [r["text"] for r in reviews]

    # Step 2: Score
    _step(2, "Sentiment, severity, churn, feature requests")
    scored = []
    for r in reviews:
        scored.append({
            **r,
            "sentiment":          score_sentiment(r["text"]),
            "severity":           score_severity(r["text"]),
            "actionability":      score_actionability(r["text"]),
            "churn_risk":         score_churn_risk(r["text"]),
            "feature_request":    is_feature_request(r["text"]),
            "cluster_id":         None,
            "cluster_label":      None,
            "cluster_confidence": None,
            "is_noise":           None,
            "is_representative":  None,
            "umap_2d_x":          None,
            "umap_2d_y":          None,
        })
    print(f"  Scored {len(scored)} reviews.")

    # Step 3: Embed (semantic vectors, not keywords)
    _step(3, "Embedding reviews")
    embeddings = embed_texts(texts)
    print(f"  Shape: {embeddings.shape}")

    # Step 4: Reduce
    _step(4, "UMAP dimension reduction")
    reduced_5d, coords_2d = reduce_dimensions(embeddings, n_components=5)
    print(f"  Reduced shape: {reduced_5d.shape}")

    # Step 5: Cluster (HDBSCAN discovers theme count; no forced k)
    _step(5, "HDBSCAN semantic clustering")
    labels, hdb_probs = cluster_embeddings(reduced_5d)

    # Step 6: Confidence + representatives
    _step(6, "Confidence and representative reviews")
    confidence = compute_confidence(reduced_5d, labels, hdb_probs)
    reps = find_representatives(embeddings, labels)
    ranked_reps = ranked_representatives(embeddings, labels, n=12)

    # TF-IDF is a signal layer only — not how clusters are discovered
    _step(7, "Keyword signals (secondary)")
    cluster_info = label_clusters(reviews, labels)
    for cid, info in sorted(cluster_info.items()):
        print(f"  Cluster {cid:2d}: {info['label']:<35s}  kw={info['keywords']}")

    _step(8, "Attaching cluster data")
    for i, (review, label, conf) in enumerate(zip(scored, labels, confidence)):
        cid = int(label)
        info = cluster_info.get(cid, {})
        review.update({
            "cluster_id":         cid,
            "cluster_label":      info.get("label", f"Cluster {cid}"),
            "cluster_confidence": float(conf),
            "is_noise":           cid == -1,
            "is_representative":  reps.get(cid) == i,
            "umap_2d_x":          round(float(coords_2d[i][0]), 6),
            "umap_2d_y":          round(float(coords_2d[i][1]), 6),
        })

    cluster_signals = extract_cluster_signals(scored)
    cluster_phrases = extract_cluster_phrases(scored)

    _step(9, "Theme stats, LLM naming, opportunities")
    cluster_summary = _aggregate(
        reviews, labels, cluster_info, scored,
        cluster_signals, cluster_phrases,
        ranked_reps=ranked_reps,
    )

    output = {
        "meta": {
            "total_reviews":   len(reviews),
            "n_clusters":      sum(1 for c in cluster_summary if not c["is_noise"]),
            "n_noise_points":  int(sum(1 for l in labels if l == -1)),
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "embedding_dims":  int(embeddings.shape[1]),
            "umap_dims":       5,
            "clustering_algo": "HDBSCAN (sklearn)",
            "hdbscan_params": {
                "min_cluster_size":         "auto",
                "cluster_selection_method": "eom",
            },
            "llm": groq_configured(),
            "pipeline": "embed → umap → hdbscan → llm themes",
            **prep_meta,
        },
        "cluster_summary": cluster_summary,
        "reviews":         scored,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nJSON output written to: {output_path}")

    # Auto-generate companion Excel output
    excel_path = output_path.replace(".json", "_output.xlsx")
    try:
        _write_output_excel(output, excel_path)
        print(f"Excel output written to: {excel_path}")
    except Exception as e:
        print(f"  Warning: Excel output failed: {e}")

    # Summary table
    _sep()
    print("CLUSTER PRIORITY RANKING")
    _sep()
    print(f"{'#':<3} {'Label':<35} {'N':>5}  {'Priority':>8}  {'Sentiment':>9}  {'HighSev':>7}")
    print("-" * 72)
    for rank, c in enumerate(cluster_summary, 1):
        if not c["is_noise"]:
            print(
                f"{rank:<3} {c['cluster_label']:<35} {c['review_count']:>5}  "
                f"{c['priority_score']:>8.3f}  {c['avg_sentiment']:>9.3f}  "
                f"{c['high_severity_count']:>7}"
            )

    return output


# ── Helpers ───────────────────────────────────────────────────────────────────

_SEVERITY_ORDER = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}

_CLUSTER_COLORS = [
    "#f05454", "#9b70f5", "#f0a030", "#f07840",
    "#3fbe7a", "#4da8f5", "#f0c454", "#e056a0",
    "#56c8c8", "#a0a0ff", "#80c060", "#d07030",
]


def _aggregate(
    reviews: list[dict],
    labels,
    cluster_info: dict,
    scored: list[dict],
    cluster_signals: dict | None = None,
    cluster_phrases: dict | None = None,
    ranked_reps: dict | None = None,
) -> list[dict]:
    cluster_signals = cluster_signals or {}
    cluster_phrases = cluster_phrases or {}
    ranked_reps = ranked_reps or {}
    total = max(len(scored), 1)

    clusters: dict[int, list[int]] = defaultdict(list)
    for i, label in enumerate(labels):
        clusters[int(label)].append(i)

    summary = []
    color_idx = 0

    for cid, indices in clusters.items():
        cr   = [scored[i] for i in indices]
        info = cluster_info.get(cid, {})

        sent_scores = [r["sentiment"]["compound"] for r in cr]
        sev_scores  = [r["severity"]["score"] for r in cr]
        act_scores  = [r["actionability"]["score"] for r in cr]
        conf_scores = [r["cluster_confidence"] for r in cr]

        neg   = sum(1 for r in cr if r["sentiment"]["label"] == "Negative")
        pos   = sum(1 for r in cr if r["sentiment"]["label"] == "Positive")
        hi_sv = sum(1 for r in cr if r["severity"]["label"] in ("Critical", "High"))
        feat  = sum(1 for r in cr if r.get("feature_request"))
        churn_n = sum(
            1 for r in cr
            if (r.get("churn_risk") or {}).get("label") in ("High", "Medium")
        )

        n = len(indices)
        share = n / total
        neg_share = neg / n if n else 0
        opportunity = round(share * neg_share * 100, 4)
        avg_sent = round(float(np.mean(sent_scores)), 4)
        avg_sev = round(float(np.mean(sev_scores)), 4)
        label_str = info.get("label", f"Cluster {cid}")

        color = _CLUSTER_COLORS[color_idx % len(_CLUSTER_COLORS)] if cid != -1 else "#666666"
        if cid != -1:
            color_idx += 1

        quotes = []
        for idx in ranked_reps.get(cid, [])[:8]:
            if 0 <= idx < len(scored):
                t = " ".join((scored[idx].get("text") or "").split())
                if t:
                    quotes.append(t[:280])

        summary.append({
            "cluster_id":            cid,
            "cluster_label":         label_str,
            "is_noise":              cid == -1,
            "top_keywords":          info.get("keywords", []),
            "review_count":          n,
            "review_ids":            [reviews[i]["id"] for i in indices],
            "share_of_reviews":      round(share, 4),
            "negative_share":        round(neg_share, 4),
            "opportunity_score":     opportunity,
            "avg_sentiment":         avg_sent,
            "avg_severity_score":    avg_sev,
            "avg_actionability":     round(float(np.mean(act_scores)), 4),
            "avg_confidence":        round(float(np.mean(conf_scores)), 4),
            "negative_review_count": neg,
            "positive_review_count": pos,
            "high_severity_count":   hi_sv,
            "feature_request_count": feat,
            "churn_review_count":    churn_n,
            "priority_score":        round(
                0.45 * min(opportunity / 15.0, 1.0)
                + 0.30 * avg_sev
                + 0.15 * (churn_n / n)
                + 0.10 * min(share * 5, 1.0),
                4,
            ),
            "signals":       cluster_signals.get(cid, []),
            "phrases":       cluster_phrases.get(cid, {}),
            "rep_quotes":    quotes,
            "taxonomy":      {},
            "color":         color,
        })

    # Taxonomy: LLM reads representative reviews and names specific themes
    non_noise = [c for c in summary if not c["is_noise"]]
    if non_noise:
        print("  Interpreting clusters with LLM...")
        named = interpret_clusters(summary, scored, ranked_indices=ranked_reps)
        if not named:
            history = load_taxonomy_history()
            previous_vocab = None
            if history:
                try:
                    last_date = max(history.keys())
                    prev_snap = history[last_date]
                    previous_vocab = list({
                        v.get("l1") for v in prev_snap.values()
                        if v.get("l1") and v.get("l1").lower() not in (
                            "user satisfaction", "product experience", "satisfaction",
                            "general", "praise", "issues", "experience",
                        )
                    })
                except Exception:
                    pass

            l1_map, vocab = assign_l1_globally(non_noise, previous_vocab=previous_vocab)
            sorted_by_size = sorted(non_noise, key=lambda c: c["review_count"], reverse=True)
            used_themes = []
            for c in sorted_by_size:
                cid = c["cluster_id"]
                l1_label = l1_map.get(cid, vocab[0] if vocab else "Other")
                tax = generate_cluster_taxonomy(
                    c["cluster_label"],
                    c["top_keywords"],
                    c["avg_sentiment"],
                    c["review_count"],
                    l1_label,
                    used_themes=used_themes,
                )
                c["taxonomy"] = tax
                theme = tax.get("theme", "")
                if theme:
                    used_themes.append(theme)
            normalize_cluster_taxonomies(summary)
            apply_unique_headings(summary)

        from datetime import date
        history = load_taxonomy_history()
        snap = {str(c["cluster_id"]): c.get("taxonomy") or {} for c in non_noise}
        history[date.today().isoformat()] = snap
        save_taxonomy_history(history)
    else:
        for c in summary:
            c["taxonomy"] = assign_taxonomy(c["cluster_label"], c["avg_sentiment"])

    for c in summary:
        if c["is_noise"] and not c["taxonomy"]:
            c["taxonomy"] = assign_taxonomy(c["cluster_label"], c["avg_sentiment"])

    # Merge only exact duplicate headings after naming
    summary = _merge_duplicate_themes(summary, scored)

    heading_by_id = {c["cluster_id"]: c["cluster_label"] for c in summary if not c.get("is_noise")}
    for r in scored:
        cid = r.get("cluster_id")
        if cid in heading_by_id:
            r["cluster_label"] = heading_by_id[cid]

    print("  Writing negative vs churn summaries...")
    attach_cluster_insights(summary, scored)

    summary.sort(key=lambda x: x["priority_score"], reverse=True)
    return summary


def _keyword_jaccard(a, b) -> float:
    sa, sb = set(a or []), set(b or [])
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _heading_key(label: str) -> str:
    import re as _re
    return _re.sub(r"[^a-z0-9]+", " ", (label or "").lower()).strip()


def _merge_duplicate_themes(summary, scored=None):
    """Merge clusters that share a heading or highly overlapping keywords. Remap reviews."""

    non_noise = [c for c in summary if not c.get("is_noise")]
    noise = [c for c in summary if c.get("is_noise")]
    non_noise.sort(key=lambda c: -c["review_count"])

    keep = []
    absorbed = {}  # old_id -> keep_id

    for c in non_noise:
        merged_into = None
        for existing in keep:
            same_name = _heading_key(c["cluster_label"]) == _heading_key(existing["cluster_label"])
            if same_name:
                merged_into = existing
                break
        if merged_into is None:
            keep.append(c)
            continue

        n1 = merged_into["review_count"]
        n2 = c["review_count"]
        total = n1 + n2
        for metric in ("avg_sentiment", "avg_severity_score",
                       "avg_actionability", "avg_confidence"):
            merged_into[metric] = round(
                (merged_into[metric] * n1 + c[metric] * n2) / total, 4
            )
        merged_into["review_count"] = total
        merged_into["review_ids"] += c["review_ids"]
        merged_into["negative_review_count"] += c["negative_review_count"]
        merged_into["positive_review_count"] += c["positive_review_count"]
        merged_into["high_severity_count"] += c["high_severity_count"]
        merged_into["priority_score"] = round(
            0.5 * merged_into["avg_severity_score"]
            + 0.3 * (merged_into["negative_review_count"] / total)
            + 0.2 * min(total / 10, 1.0),
            4,
        )
        existing_terms = {s["term"] for s in merged_into.get("signals", [])}
        for s in c.get("signals", []):
            if s["term"] not in existing_terms:
                merged_into["signals"].append(s)
        for phrase, count in c.get("phrases", {}).items():
            merged_into["phrases"][phrase] = merged_into["phrases"].get(phrase, 0) + count

        absorbed[c["cluster_id"]] = merged_into["cluster_id"]
        print(f"  Merged '{c['cluster_label']}' into '{merged_into['cluster_label']}' ({total} reviews)")

    if scored and absorbed:
        for r in scored:
            old = r.get("cluster_id")
            if old in absorbed:
                keep_id = absorbed[old]
                r["cluster_id"] = keep_id
                keeper = next((k for k in keep if k["cluster_id"] == keep_id), None)
                if keeper:
                    r["cluster_label"] = keeper["cluster_label"]

    return keep + noise


def _write_output_excel(output, path):
    """Generate an Enterpret-style multi-sheet workbook."""
    from openpyxl import Workbook

    wb = Workbook()
    reviews = output.get("reviews", [])
    clusters = [c for c in output.get("cluster_summary", []) if not c.get("is_noise")]
    meta = output.get("meta", {})

    ws = wb.active
    ws.title = "Dataset Summary"
    ws.append(["Metric", "Value"])
    for key, label in (
        ("original_reviews", "Original reviews"),
        ("duplicates_removed", "Duplicates removed"),
        ("final_reviews", "Final reviews"),
        ("n_clusters", "Themes discovered"),
        ("llm", "LLM naming"),
        ("pipeline", "Pipeline"),
    ):
        ws.append([label, meta.get(key, "")])

    ws2 = wb.create_sheet("Theme Insights")
    ws2.append([
        "Theme", "L1 Area", "Reviews", "Share", "Avg Sentiment",
        "Negative share", "Opportunity", "Priority /100",
        "Description", "Customer need", "Pain point",
        "Positive driver", "Root cause (hypothesis)", "Recommended action",
        "Subthemes",
    ])
    for c in clusters:
        tax = c.get("taxonomy") or {}
        ws2.append([
            c.get("cluster_label", ""),
            tax.get("l1", ""),
            c.get("review_count", 0),
            c.get("share_of_reviews", 0),
            round(c.get("avg_sentiment", 0), 3),
            c.get("negative_share", 0),
            c.get("opportunity_score", 0),
            round(c.get("priority_score", 0) * 100),
            c.get("description", ""),
            c.get("customer_need", ""),
            c.get("pain_point", ""),
            c.get("positive_driver", ""),
            c.get("likely_root_cause", ""),
            c.get("recommended_action", ""),
            "; ".join(c.get("subthemes") or []),
        ])

    ws3 = wb.create_sheet("Theme Metrics")
    ws3.append([
        "Theme", "Reviews", "Share", "Negative", "Positive",
        "Feature requests", "Churn risk", "High severity", "Avg sentiment",
    ])
    for c in clusters:
        ws3.append([
            c.get("cluster_label", ""),
            c.get("review_count", 0),
            c.get("share_of_reviews", 0),
            c.get("negative_review_count", 0),
            c.get("positive_review_count", 0),
            c.get("feature_request_count", 0),
            c.get("churn_review_count", 0),
            c.get("high_severity_count", 0),
            round(c.get("avg_sentiment", 0), 3),
        ])

    ws4 = wb.create_sheet("Representative Quotes")
    ws4.append(["Theme", "Rank", "Review"])
    for c in clusters:
        for rank, quote in enumerate(c.get("rep_quotes") or [], start=1):
            ws4.append([c.get("cluster_label", ""), rank, quote])

    ws5 = wb.create_sheet("Reviews")
    ws5.append([
        "ID", "Name", "Date", "Review Text", "Sentiment", "Sent Score",
        "Severity", "Theme", "L1", "Feature request", "Churn",
    ])
    for r in reviews:
        sent = r.get("sentiment", {})
        sev = r.get("severity", {})
        tax_l1 = ""
        cid = r.get("cluster_id")
        for c in clusters:
            if c.get("cluster_id") == cid:
                tax_l1 = (c.get("taxonomy") or {}).get("l1", "")
                break
        ws5.append([
            r.get("id", ""), r.get("name", ""), r.get("date", ""),
            r.get("text", ""),
            sent.get("label", ""), round(sent.get("compound", 0), 3),
            sev.get("label", ""),
            r.get("cluster_label", ""),
            tax_l1,
            "Yes" if r.get("feature_request") else "",
            (r.get("churn_risk") or {}).get("label", ""),
        ])

    ws6 = wb.create_sheet("Negative Reviews")
    ws6.append(["Theme", "Sentiment score", "Review"])
    negs = [r for r in reviews if (r.get("sentiment") or {}).get("label") == "Negative"]
    negs.sort(key=lambda r: (r.get("sentiment") or {}).get("compound", 0))
    for r in negs:
        ws6.append([
            r.get("cluster_label", ""),
            round((r.get("sentiment") or {}).get("compound", 0), 3),
            r.get("text", ""),
        ])

    ws7 = wb.create_sheet("Feature Requests")
    ws7.append(["Theme", "Review"])
    for r in reviews:
        if r.get("feature_request"):
            ws7.append([r.get("cluster_label", ""), r.get("text", "")])

    wb.save(path)


def _sep():
    print("\n" + "=" * 60)


def _step(n: int, name: str):
    print(f"\n-- Step {n}: {name} --")
