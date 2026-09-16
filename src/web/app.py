"""
Flask web server for the Voice of Customer Intelligence Dashboard.

Routes
------
  GET  /                      → Dashboard HTML (data injected via Jinja2)
  GET  /api/data              → JSON: clusters + reviews
  POST /api/upload            → Upload file (xlsx/xls/csv/json/txt), run ML pipeline
  POST /api/upload-text       → Upload raw pasted text, run ML pipeline
  POST /api/sample            → Run pipeline on built-in demo reviews
"""

import json
import tempfile
import traceback
from pathlib import Path

from flask import Flask, render_template, request, jsonify

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
except ImportError:
    pass

_TEMPLATE_DIR = Path(__file__).parent / "templates"

_SAMPLE_REVIEWS = [
    ("Priya S", "2026-01-04", "Checkout keeps failing at payment. I entered my card twice and got 'transaction declined' even though my bank approved it. Lost a cart of ₹2,400."),
    ("Rahul M", "2026-01-05", "Payment gateway times out every time I try UPI. The spinner just hangs and then says payment failed. Extremely frustrating."),
    ("Ananya K", "2026-01-06", "I was charged twice for the same order. Support said they would refund but nothing has come through in 5 days. Never using this checkout again."),
    ("Vikram P", "2026-01-07", "COD option disappeared at the last step. I rely on cash on delivery and now I cannot complete my order at all."),
    ("Neha R", "2026-01-08", "Saved cards don't load on checkout. I have to type 16 digits every single time. Please fix the payment page."),
    ("Amit T", "2026-01-09", "Wallet balance is not applying at checkout. I have ₹500 in wallet but the payable amount does not change."),
    ("Sana H", "2026-01-10", "After OTP the page reloads and my cart is empty. I have tried three times. Payment flow is completely broken."),
    ("Karan D", "2026-01-11", "International cards are rejected with no explanation. Your checkout error messages are useless."),
    ("Meera L", "2026-01-12", "The app is painfully slow. Home feed takes 8-10 seconds to load on WiFi. I am about to switch to a competitor."),
    ("Arjun N", "2026-01-13", "Search results take forever and then show a blank screen. Performance has gotten worse after the last update."),
    ("Divya C", "2026-01-14", "Scrolling the product list stutters constantly. Feels like the app is using too much memory and then crashes."),
    ("Rohit J", "2026-01-15", "App crashes when I open notifications. Happens every day. I have to reinstall just to use it."),
    ("Isha B", "2026-01-16", "Images on product pages load as grey boxes. Slow network handling is terrible. I cannot see what I am buying."),
    ("Nikhil V", "2026-01-17", "Launch time is over 12 seconds on Android. This is unusable. Please optimize startup."),
    ("Pooja G", "2026-01-18", "The app freezes when I filter by price. I wait, nothing happens, then it force-closes."),
    ("Siddharth A", "2026-01-19", "Offline mode just shows a spinner forever instead of cached content. Very slow experience overall."),
    ("Fatima Q", "2026-01-20", "Customer support never replies. I raised a ticket 8 days ago about a missing refund and still silence."),
    ("Harsh W", "2026-01-21", "Chatbot only repeats FAQs and cannot escalate to a human. I need someone to actually help with my order."),
    ("Leela Y", "2026-01-22", "Called support three times, got disconnected twice, and the agent had no order history. Worst support experience."),
    ("Omar Z", "2026-01-23", "Email support bounced. Live chat says 'all agents busy' for hours. I am cancelling my subscription."),
    ("Kavya E", "2026-01-24", "Your help centre articles are outdated. The refund policy page still talks about a feature you removed."),
    ("Manish F", "2026-01-25", "Ticket #4412 has been 'in progress' for two weeks. No update. I will switch if this is not resolved."),
    ("Riya U", "2026-01-26", "Support asked me to send the same screenshots four times. There is no ownership of issues."),
    ("Dev S", "2026-01-27", "I cannot reach anyone on weekends. For a paid product, 24/7 support should actually exist."),
    ("Tara I", "2026-01-28", "Search is useless. I type exact product names and get unrelated results. Filters do not stick."),
    ("Yash C", "2026-01-29", "There is no way to save a search. I have to re-enter the same keywords every time. Please add saved searches."),
    ("Bhavya M", "2026-01-30", "Wishlist items disappear after logout. Also missing a recently viewed section which every competitor has."),
    ("Aditya R", "2026-01-31", "Cannot sort by rating on search results. The ranking feels random and I cannot find quality products."),
    ("Sneha P", "2026-02-01", "Voice search is missing and the keyboard suggestions are irrelevant. Discovery is broken."),
    ("Gaurav K", "2026-02-02", "No dark mode, no export of order history, and no bulk cancel. Basic features are missing."),
    ("Nisha T", "2026-02-03", "Category pages don't show how many items match a filter until after I click. Search UX needs a redesign."),
    ("Varun L", "2026-02-04", "I want email alerts when a waitlisted item is back. That feature does not exist and I keep checking manually."),
]

_CLUSTER_COLORS = [
    "#f05454", "#9b70f5", "#f0a030", "#f07840",
    "#3fbe7a", "#4da8f5", "#f0c454", "#e056a0",
    "#56c8c8", "#a0a0ff", "#80c060", "#d07030",
]

_product_name = [""]  # mutable container so inner functions can update it


def create_app(pipeline_data: dict) -> Flask:
    app = Flask(__name__, template_folder=str(_TEMPLATE_DIR))
    app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024
    app.config["TEMPLATES_AUTO_RELOAD"] = True
    app.jinja_env.auto_reload = True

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

    @app.route("/api/status")
    def api_status():
        from src.analysis.llm import groq_configured
        return jsonify({
            "reviews": len(reviews),
            "clusters": len(clusters),
            "product_name": _product_name[0],
            "llm": groq_configured(),
        })

    @app.route("/api/llm-key", methods=["POST"])
    def save_llm_key():
        from src.analysis.llm import persist_api_key, groq_configured
        payload = request.get_json(silent=True) or {}
        key = (payload.get("key") or request.form.get("key") or "").strip()
        persist_api_key(key)
        return jsonify({"ok": True, "llm": groq_configured()})

    @app.route("/api/sample", methods=["POST"])
    def load_sample():
        """Run the ML pipeline on built-in demo reviews so the dashboard is usable immediately."""
        _product_name[0] = "Demo Shop"
        try:
            return _run_and_respond(_SAMPLE_REVIEWS, clusters, reviews)
        except Exception as e:
            traceback.print_exc()
            return jsonify({"error": str(e)}), 500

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
            "llm": pipeline_data.get("meta", {}).get("llm", False),
        },
    })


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

        heading = taxonomy.get("theme") or taxonomy.get("l3") or cs["cluster_label"]
        clusters.append({
            "id":            cs["cluster_id"],
            "label":         heading,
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
            "l3":            heading,
            "theme":         heading,
            "subtheme":      taxonomy.get("subtheme", ""),
            "subthemes":     cs.get("subthemes") or [],
            "description":   cs.get("description") or "",
            "customer_need": cs.get("customer_need") or "",
            "pain_point":    cs.get("pain_point") or "",
            "positive_driver": cs.get("positive_driver") or "",
            "likely_root_cause": cs.get("likely_root_cause") or "",
            "recommended_action": cs.get("recommended_action") or "",
            "share":         round(cs.get("share_of_reviews", 0), 4),
            "neg_share":     round(cs.get("negative_share", 0), 4),
            "opportunity":   round(cs.get("opportunity_score", 0), 2),
            "feature_n":     cs.get("feature_request_count", 0),
            "rep_quotes":    cs.get("rep_quotes") or [],
            "neg_insight":   cs.get("neg_insight") or {},
            "churn_insight": cs.get("churn_insight") or {},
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
            "feat":  bool(r.get("feature_request")),
            "text":  r["text"],
        })

    return clusters, reviews
