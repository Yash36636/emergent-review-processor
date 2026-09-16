"""
Shared LLM helper for Groq API calls.

Uses urllib.request with GROQ_API_KEY from the project .env.
"""

import time
import json
import os
import re
import urllib.request
import urllib.error
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]

try:
    from dotenv import load_dotenv
    load_dotenv(_ROOT / ".env")
except ImportError:
    pass

GROQ_MODELS = [
    os.environ.get("GROQ_MODEL", "").strip(),
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3.6-27b",
]
GROQ_MODELS = [m for m in GROQ_MODELS if m]


def groq_configured() -> bool:
    return bool(os.environ.get("GROQ_API_KEY", "").strip())


def persist_api_key(key: str) -> bool:
    """Save a Groq key to process env and .env. Returns True if a key is now set."""
    key = (key or "").strip()
    if not key:
        return groq_configured()
    os.environ["GROQ_API_KEY"] = key
    env_path = _ROOT / ".env"
    lines = []
    if env_path.exists():
        lines = env_path.read_text(encoding="utf-8").splitlines()
    out, written = [], False
    for line in lines:
        if line.startswith("GROQ_API_KEY="):
            out.append(f"GROQ_API_KEY={key}")
            written = True
        else:
            out.append(line)
    if not written:
        if out and out[-1].strip():
            out.append("")
        out.append(f"GROQ_API_KEY={key}")
    env_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return True


def call_groq(prompt, max_tokens=600, json_mode=False):
    """Call Groq API and return raw text. Strips markdown fences."""
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GROQ_API_KEY not set. Add it to .env.")

    last_err = None
    # gpt-oss spends some of max_tokens on hidden reasoning
    tokens = max(int(max_tokens or 600), 256)
    for model in GROQ_MODELS:
        try:
            return _call_groq_model(api_key, model, prompt, tokens, json_mode)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")[:500]
            last_err = e
            print(f"  Groq {model} failed ({e.code}): {body}", flush=True)
            if e.code == 429:
                wait = 8.0
                m = re.search(r"try again in ([0-9.]+)s", body, re.I)
                if m:
                    wait = min(float(m.group(1)) + 0.5, 20.0)
                time.sleep(wait)
                try:
                    return _call_groq_model(api_key, model, prompt, tokens, json_mode)
                except Exception:
                    continue
            if e.code in (400, 404):
                continue
            raise
    raise last_err or RuntimeError("Groq call failed")


def _call_groq_model(api_key, model, prompt, max_tokens, json_mode):
    payload_obj = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.2,
    }
    if json_mode:
        payload_obj["response_format"] = {"type": "json_object"}

    payload = json.dumps(payload_obj)
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/chat/completions",
        data=payload.encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + api_key,
            "User-Agent": "Mozilla/5.0 VocIntel/1.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        if json_mode and e.code == 400:
            return _call_groq_model(api_key, model, prompt, max_tokens, False)
        raise

    raw = data["choices"][0]["message"]["content"].strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    return raw


def parse_llm_json(raw: str):
    """Parse JSON object or array from an LLM response."""
    raw = (raw or "").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    obj = re.search(r"\{.*\}", raw, re.S)
    if obj:
        try:
            return json.loads(obj.group(0))
        except json.JSONDecodeError:
            pass
    arr = re.search(r"\[.*\]", raw, re.S)
    if arr:
        return json.loads(arr.group(0))
    raise ValueError("LLM did not return valid JSON")
