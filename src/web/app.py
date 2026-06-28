"""
Flask web server for the Voice of Customer Intelligence Dashboard.

Routes
------
  GET  /                      → Dashboard HTML (data injected via Jinja2)
  GET  /api/data              → JSON: clusters + reviews
  POST /api/upload            → Upload file (xlsx/xls/csv/json/txt), run ML pipeline
  POST /api/upload-text       → Upload raw pasted text, run ML pipeline
  POST /api/chat              → Groq AI chatbot proxy
  POST /api/generate-insight  → Generate per-cluster PM insight via Groq
"""

import json
import os
import tempfile
import traceback
import urllib.request
import urllib.error
from pathlib import Path

from flask import Flask, render_template, request, jsonify

_TEMPLATE_DIR = Path(__file__).parent / "templates"

_CLUSTER_COLORS = [
    "#f05454", "#9b70f5", "#f0a030", "#f07840",
    "#3fbe7a", "#4da8f5", "#f0c454", "#e056a0",
    "#56c8c8", "#a0a0ff", "#80c060", "#d07030",
]

_product_name = [""]  # mutable container so inner functions can update it


def create_app(pipeline_data: dict) -> Flask:
    app = Flask(__name__, template_folder=str(_TEMPLATE_DIR))
    app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024

    clusters, reviews = _transform_pipeline_data(pipeline_data)

    @app.route("/")
    def dashboard():
        return render_template(
            "dashboard.html",
            clusters_json=json.dumps(clusters, ensure_ascii=False),
            reviews_json=json.dumps(reviews, ensure_ascii=False),
            product_name=_product_name[0] or "",
        )

    @app.route("/api/data")
    def api_data():
        return jsonify({
            "clusters": clusters,
            "reviews": reviews,
            "product_name": _product_name[0],
        })

    # ── AI helpers ────────────────────────────────────────────────────────────

    def _call_groq_direct(payload: dict) -> tuple[dict, int]:
        api_key = os.environ.get("GROQ_API_KEY", "").strip()
        if not api_key:
            return {"error": "GROQ_API_KEY not set in .env"}, 400
        req = urllib.request.Request(
            "https://api.groq.com/openai/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "Mozilla/5.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                return json.loads(resp.read()), 200
        except urllib.error.HTTPError as e:
            try:
                err_body = json.loads(e.read().decode("utf-8", errors="replace"))
            except Exception:
                err_body = {"error": f"HTTP {e.code}"}
            return err_body, min(e.code, 502)
        except Exception as e:
            return {"error": str(e)}, 502

    def _call_ai_api(payload: dict) -> tuple[dict, int]:
        proxy_url = os.environ.get("AI_PROXY_URL", "").strip()
        use_proxy = proxy_url and os.environ.get("USE_AI_PROXY", "").lower() in ("1", "true", "yes")

        if use_proxy:
            try:
                req = urllib.request.Request(
                    f"{proxy_url.rstrip('/')}/api/grok",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=90) as resp:
                    return json.loads(resp.read()), 200
            except (OSError, urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
                print(f"  [AI] Proxy error ({e}), falling back to Groq direct")
                return _call_groq_direct(payload)
            except Exception as e:
                print(f"  [AI] Proxy error ({e}), falling back to Groq direct")
                return _call_groq_direct(payload)
        return _call_groq_direct(payload)

    # ── Routes ────────────────────────────────────────────────────────────────

    @app.route("/api/chat", methods=["POST"])
    def chat_proxy():
        body = request.get_json(force=True)
        data, status = _call_ai_api(body)
        if "choices" not in data:
            data = {"choices": [{"message": {"content": data.get("error", "Unknown error")}}]}
        return jsonify(data), status

    @app.route("/api/generate-insight", methods=["POST"])
    def generate_insight():
        payload = request.get_json(force=True)
        cluster_id = payload.get("cluster_id")

        cluster = next((c for c in clusters if c["id"] == cluster_id), None)
        if not cluster:
            return jsonify({"error": f"Cluster {cluster_id} not found."}), 404

        cluster_reviews = [r for r in reviews if r["cid"] == cluster_id]
        prompt = _build_insight_prompt(cluster, cluster_reviews, len(reviews), _product_name[0])

        ai_payload = {
            "model": "llama-3.1-8b-instant",
            "max_tokens": 2500,
            "messages": [{"role": "user", "content": prompt}],
        }
        data, status = _call_ai_api(ai_payload)
        if status >= 400:
            return jsonify({"error": data.get("error", data.get("message", str(data)))}), status
        text = data.get("choices", [{}])[0].get("message", {}).get("content", "")
        return jsonify({"insight": text, "cluster_id": cluster_id})

    @app.route("/api/upload", methods=["POST"])
    def upload_and_process():
        """Accept a file upload (xlsx/xls/csv/json/txt), run full ML pipeline."""
        f = request.files.get("file")
        if not f or not f.filename:
            return jsonify({"error": "No file uploaded."}), 400

        ext = Path(f.filename).suffix.lower()
        allowed = {".xlsx", ".xls", ".csv", ".json", ".txt"}
        if ext not in allowed:
            return jsonify({"error": f"Unsupported file type '{ext}'. Accepted: xlsx, xls, csv, json, txt"}), 400

        name = request.form.get("product_name", "").strip()
        if name:
            _product_name[0] = name

        suffix = ext if ext != ".xls" else ".xls"
        tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        try:
            f.save(tmp.name)
            tmp.close()
            raw = _parse_file(tmp.name, ext)
            if not raw:
                return jsonify({"error": "No reviews found in the uploaded file."}), 400
            return _run_and_respond(raw, clusters, reviews)
        except Exception as e:
            traceback.print_exc()
            return jsonify({"error": str(e)}), 500
        finally:
            try:
                Path(tmp.name).unlink(missing_ok=True)
            except Exception:
                pass

    @app.route("/api/upload-text", methods=["POST"])
    def upload_text():
        """Accept pasted plain text feedback, run ML pipeline."""
        body = request.get_json(force=True)
        text = (body.get("text") or "").strip()
        if not text:
            return jsonify({"error": "No text provided."}), 400

        name = (body.get("product_name") or "").strip()
        if name:
            _product_name[0] = name

        from src.parsers import parse_text_reviews
        raw = parse_text_reviews(text)
        if not raw:
            return jsonify({"error": "Could not extract any reviews. Separate each review with a blank line."}), 400

        try:
            return _run_and_respond(raw, clusters, reviews)
        except Exception as e:
            traceback.print_exc()
            return jsonify({"error": str(e)}), 500

    return app


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_file(path: str, ext: str) -> list[tuple[str, str, str]]:
    from src.parsers import (
        parse_xlsx_reviews, parse_csv_reviews,
        parse_json_reviews, parse_text_file, parse_docx_reviews,
    )
    dispatch = {
        ".xlsx": parse_xlsx_reviews,
        ".xls":  parse_xlsx_reviews,
        ".csv":  parse_csv_reviews,
        ".json": parse_json_reviews,
        ".txt":  parse_text_file,
        ".docx": parse_docx_reviews,
    }
    parser = dispatch.get(ext)
    if parser is None:
        raise ValueError(f"No parser for extension '{ext}'")
    return parser(path)


def _run_and_respond(
    raw: list[tuple[str, str, str]],
    clusters: list,
    reviews: list,
) -> "flask.Response":
    from flask import jsonify

    review_dicts = [
        {"id": i + 1, "name": name, "date": date, "text": text}
        for i, (name, date, text) in enumerate(raw)
    ]

    from src.analysis import run_pipeline
    json_tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False).name
    pipeline_data = run_pipeline(review_dicts, output_path=json_tmp)
    try:
        Path(json_tmp).unlink(missing_ok=True)
    except Exception:
        pass

    new_clusters, new_reviews = _transform_pipeline_data(pipeline_data)
    clusters.clear(); clusters.extend(new_clusters)
    reviews.clear();  reviews.extend(new_reviews)

    return jsonify({
        "ok": True,
        "clusters": clusters,
        "reviews": reviews,
        "meta": {
            "total_reviews": len(reviews),
            "n_clusters": len(clusters),
        },
    })


def _build_insight_prompt(
    cluster: dict,
    cluster_reviews: list,
    total_reviews: int,
    product_name: str = "",
) -> str:
    product_ctx = f" for **{product_name}**" if product_name else ""

    signals_text = ", ".join(
        f'"{s["term"]}" (TF-IDF {s["tfidf"]:.2f}, in {s["pct"]:.0f}% of reviews)'
        for s in cluster.get("signals", [])[:6]
    )
    phrases_text = ", ".join(
        f'"{p}" ({c}x)' for p, c in list(cluster.get("phrases", {}).items())[:5]
    )

    reps = [r for r in cluster_reviews if r.get("rep")]
    others = [r for r in cluster_reviews if not r.get("rep")]
    sample_reviews = []
    churn_count = 0
    for r in (reps + others)[:8]:
        churn_label = r.get("churn", {}).get("l", "None") if isinstance(r.get("churn"), dict) else "None"
        if churn_label in ("High", "Medium"):
            churn_count += 1
        sample_reviews.append(
            f'  - [{r["sent"]["l"]}, sev {r["sev"]["s"]}, churn:{churn_label}] "{r["text"][:300]}"'
        )
    reviews_block = "\n".join(sample_reviews)
    pct_of_total = (cluster["count"] / total_reviews * 100) if total_reviews else 0

    return f"""You are a senior product intelligence analyst. Analyse this cluster of customer feedback{product_ctx} and produce a structured actionable insight report.

## Cluster Data
- **Name:** {cluster["label"]}
- **Review count:** {cluster["count"]} ({pct_of_total:.1f}% of all feedback)
- **Avg sentiment:** {cluster["sentiment"]} (scale: -1 to +1)
- **Avg severity:** {cluster["severity"]} / 10
- **Avg actionability:** {cluster["actionability"]}
- **Negative reviews:** {cluster["neg"]} · Positive: {cluster["pos"]}
- **High-severity reviews:** {cluster["hsev"]}
- **Churn-risk reviews in sample:** {churn_count}
- **Taxonomy:** {cluster["l1"]} → {cluster["l2"]} → {cluster["l3"]} → {cluster["theme"]} → {cluster["subtheme"]}

## Discriminative Signals (TF-IDF)
{signals_text or "None extracted."}

## Repeated Phrases
{phrases_text or "None detected."}

## Sample Reviews (with churn risk labels)
{reviews_block}

---

Respond in EXACTLY this JSON format (no markdown fences, just raw JSON):
{{
  "problem_statement": "2-3 sentence plain-language description of the broken user experience",
  "evidence": "Quantitative summary with 2-3 direct quotes from the reviews above — always cite the source review",
  "root_cause_hypothesis": "Your best inference about WHY this exists — structural/design/technical cause",
  "user_impact": "Concrete effects on trust, churn, retention, or revenue — be specific and directional",
  "recommended_actions": ["Action 1: specific implementable fix", "Action 2: ...", "Action 3: ..."],
  "priority": "Critical|High|Medium|Low",
  "priority_reasoning": "1-2 sentences explaining the priority level based on severity, volume, churn signals",
  "churn_signal": "Brief note on churn intent found in reviews, or 'No churn signals detected'",
  "slack_summary": "Ready-to-paste Slack message (plain text). Format:\\n🔴/🟡/🟢 Cluster Name — PRIORITY\\n\\nProblem in 2 lines.\\n\\nStats line.\\n\\nTop fix recommendation.\\n\\n— Generated by VoC Intelligence Platform"
}}"""


# ── Pipeline → Dashboard transformer ─────────────────────────────────────────

def _transform_pipeline_data(data: dict) -> tuple[list, list]:
    cluster_summary  = data.get("cluster_summary", [])
    pipeline_reviews = data.get("reviews", [])

    clusters = []
    for i, cs in enumerate(cluster_summary):
        if cs.get("is_noise"):
            continue
        taxonomy = cs.get("taxonomy", {})

        raw_signals = cs.get("signals", cs.get("pm_signals", []))
        signals = [
            {
                "term":  s.get("term", ""),
                "tfidf": s.get("tfidf", 0),
                "raw":   s.get("raw", s.get("raw_freq", 0)),
                "pct":   s.get("pct", s.get("pct_of_cluster", 0)),
            }
            for s in raw_signals
        ]

        raw_phrases = cs.get("phrases", cs.get("repeated_phrases", {}))
        phrases = {k: v.get("count", v) if isinstance(v, dict) else v for k, v in raw_phrases.items()}

        top_kw = cs.get("top_keywords", cs.get("l3_keywords", cs.get("l1_keywords", [])))

        clusters.append({
            "id":            cs["cluster_id"],
            "label":         cs["cluster_label"],
            "color":         cs.get("color", _CLUSTER_COLORS[i % len(_CLUSTER_COLORS)]),
            "priority":      round(cs["priority_score"], 2),
            "count":         cs["review_count"],
            "sentiment":     round(cs["avg_sentiment"], 2),
            "severity":      round(cs["avg_severity_score"], 2),
            "actionability": round(cs.get("avg_actionability", 0), 2),
            "confidence":    round(cs.get("avg_confidence", 0), 2),
            "neg":           cs["negative_review_count"],
            "pos":           cs["positive_review_count"],
            "hsev":          cs["high_severity_count"],
            "signals":       signals,
            "phrases":       phrases,
            "top_keywords":  top_kw,
            "l1":            taxonomy.get("l1", ""),
            "l2":            taxonomy.get("l2", ""),
            "l3":            taxonomy.get("l3", ""),
            "theme":         taxonomy.get("theme", ""),
            "subtheme":      taxonomy.get("subtheme", ""),
        })

    reviews = []
    for r in pipeline_reviews:
        sent  = r.get("sentiment", {})
        sev   = r.get("severity", {})
        act   = r.get("actionability", {})
        churn = r.get("churn_risk", {})
        reviews.append({
            "id":    r["id"],
            "name":  r["name"],
            "date":  r["date"],
            "cid":   r.get("cluster_id", -1),
            "rep":   r.get("is_representative", False),
            "conf":  round(r.get("cluster_confidence", 0), 2),
            "sent":  {"c": round(sent.get("compound", 0), 2), "l": sent.get("label", "Neutral")},
            "sev":   {"s": round(sev.get("score", 0), 1), "l": sev.get("label", "Low")},
            "act":   {"s": round(act.get("score", 0), 2), "l": act.get("label", "Not actionable")},
            "churn": {"s": round(churn.get("score", 0), 2), "l": churn.get("label", "None")},
            "text":  r["text"],
        })

    return clusters, reviews
