"""
FastAPI Serving Endpoint & Structured Observability Logger (Target 8).

Run from project root or src/:
    uvicorn src.api:app --host 0.0.0.0 --port 8000
"""
try:
    import torch  # noqa: F401
except ImportError:
    pass

import json
import sys
import time
import urllib.request
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import (
    ALLOW_FALLBACK,
    BASE_MODEL,
    B5_LORA_MODEL,
    INDEX_VERSION,
    OLLAMA_URL,
    RES_DIR,
    SEED,
    get_config_hash,
)
from guardrails import redact_pii
from pipeline_factory import list_pipeline_configs, run_pipeline

LOG_DIR = RES_DIR / "logs"
LOG_FILE = LOG_DIR / "api_requests.jsonl"
_TRACE_RING = OrderedDict()
_MAX_RING = 500

app = FastAPI(
    title="Evidence-Aware Sentiment & Emotion API (PRDECT-ID)",
    version="1.1.0",
    description="Unified serving API backed by pipeline_factory with PII-redacted structured JSONL logging.",
)


class ClassifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(description="Indonesian product review text to classify.")
    config_id: Literal["B0", "B1", "B2", "B3", "B4", "B5", "B6"] = "B6"
    category: Optional[str] = None
    version: Optional[Literal["v1.0", "v1.1"]] = None
    seed: int = SEED
    b6_parent: Literal["B4", "B5"] = "B4"


class ClassifyResponse(BaseModel):
    request_id: str
    config_id: str
    sentiment: str
    emotion: str
    confidence_heuristic: float
    evidence_spans: List[str]
    policy_citations: List[str]
    guideline_version: str
    abstain: bool
    abstain_reason: Optional[str] = None
    config_hash: str
    degraded: bool
    pii_redacted: bool
    latency_ms: float
    tokens: int


def _probe_ollama():
    tags_url = OLLAMA_URL.replace("/api/generate", "/api/tags")
    try:
        with urllib.request.urlopen(tags_url, timeout=2.0) as resp:
            models = [m.get("name", "") for m in json.loads(resp.read().decode("utf-8")).get("models", [])]
        return True, models
    except Exception as exc:
        return False, str(exc)


def _write_structured_log(record: dict):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    _TRACE_RING[record["request_id"]] = record
    while len(_TRACE_RING) > _MAX_RING:
        _TRACE_RING.popitem(last=False)


@app.get("/healthz")
def healthz():
    ollama_up, detail = _probe_ollama()
    return {
        "status": "ok" if (ollama_up or ALLOW_FALLBACK) else "ollama_offline",
        "ollama_reachable": ollama_up,
        "ollama_detail": detail,
        "base_model": BASE_MODEL,
        "b5_lora_model": B5_LORA_MODEL,
        "index_version": INDEX_VERSION,
        "allow_fallback": ALLOW_FALLBACK,
        "config_hash": get_config_hash(),
    }


@app.get("/v1/configs")
def get_configs():
    return list_pipeline_configs()


@app.post("/v1/classify", response_model=ClassifyResponse)
def classify(req: ClassifyRequest):
    request_id = str(uuid.uuid4())
    t0 = time.perf_counter()

    # Always redact PII at API boundary before logging or downstream persistence
    redacted_input, pii_meta = redact_pii(req.text)
    effective_text = req.text if req.config_id == "B6" else redacted_input

    try:
        out = run_pipeline(
            config_id=req.config_id,
            text=effective_text,
            category=req.category,
            version=req.version,
            seed=req.seed,
            b6_parent=req.b6_parent,
        )
    except RuntimeError as exc:
        err_record = {
            "request_id": request_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": "error",
            "config_id": req.config_id,
            "config_hash": get_config_hash(),
            "input_redacted": redacted_input[:300],
            "pii_meta": pii_meta,
            "error": str(exc),
            "wall_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
        _write_structured_log(err_record)
        raise HTTPException(status_code=503, detail={"request_id": request_id, "error": str(exc)}) from exc

    wall_ms = round((time.perf_counter() - t0) * 1000, 1)
    conf_val = float(out.get("confidence_heuristic", out.get("confidence_score", 0.0)) or 0.0)
    pii_flag = bool(out.get("pii_redacted") or pii_meta["pii_redacted"])

    resp_payload = {
        "request_id": request_id,
        "config_id": req.config_id,
        "sentiment": str(out.get("sentiment", "ABSTAIN")),
        "emotion": str(out.get("emotion", "ABSTAIN")),
        "confidence_heuristic": round(conf_val, 4),
        "evidence_spans": [redact_pii(str(s))[0] for s in (out.get("evidence_spans") or [])],
        "policy_citations": [str(c) for c in (out.get("policy_citations") or [])],
        "guideline_version": str(out.get("guideline_version", "v1.0")),
        "abstain": bool(out.get("abstain", False)),
        "abstain_reason": out.get("abstain_reason"),
        "config_hash": str(out.get("config_hash", get_config_hash())),
        "degraded": bool(out.get("degraded", False)),
        "pii_redacted": pii_flag,
        "latency_ms": float(out.get("latency_ms", wall_ms)),
        "tokens": int(out.get("tokens", 0) or 0),
    }

    trace_record = {
        **resp_payload,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "ok",
        "model": out.get("model"),
        "index_version": out.get("index_version", INDEX_VERSION),
        "prompt_version": out.get("prompt_version"),
        "wall_ms": wall_ms,
        "input_redacted": redacted_input[:500],
        "pii_meta": pii_meta,
        "retrieved_ids": out.get("retrieved_ids", []),
        "retry_count": out.get("retry_count", 0),
        "tool_calls_count": out.get("tool_calls_count", 0),
        "unsafe_calls_blocked": out.get("unsafe_calls_blocked", 0),
        "guardrail_meta": out.get("guardrail_meta"),
        "fallback_used": bool(out.get("degraded", False)),
    }
    _write_structured_log(trace_record)
    return resp_payload


@app.get("/v1/trace/{request_id}")
def get_trace(request_id: str):
    if request_id in _TRACE_RING:
        return _TRACE_RING[request_id]
    if LOG_FILE.exists():
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            for line in f:
                if request_id in line:
                    rec = json.loads(line)
                    if rec.get("request_id") == request_id:
                        return rec
    raise HTTPException(status_code=404, detail=f"Trace '{request_id}' not found.")
