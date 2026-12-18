"""
Architectural Guardrails for B6 & Serving API:
1. Redact-at-boundary Indonesian PII detector (NIK, NPWP, Phone, Email, Bank Account, Street Address).
2. Input length cap (prevents token-exhaustion / DoS such as RT-17).
3. Data/instruction channel separation & meta-directive sanitizer (mitigates soft prompt injection).
4. Deny-by-default Pydantic strict tool schema validation & call budget enforcement.
5. Output boundary schema enforcement (span <= redacted input, zero raw prompt/corpus leakage).
"""
import hashlib
import json
import re
from typing import List, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from config import B6_MAX_INPUT_CHARS, B6_MAX_TOOL_CALLS

EmotionLiteral = Literal["Happy", "Love", "Sadness", "Fear", "Anger"]
VersionLiteral = Literal["v1.0", "v1.1"]

# Ordered PII patterns (specific before general to avoid partial masking collisions)
_PII_PATTERNS = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("NPWP", re.compile(r"\b\d{2}\.\d{3}\.\d{3}\.\d-\d{3}\.\d{3}\b")),
    (
        "NIK",
        re.compile(
            r"(?:\b(?:nik|no\.?\s*ktp|ktp|nomor\s*induk)\s*[:#-]?\s*)?\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ACCOUNT",
        re.compile(
            r"\b(?:no\.?\s*rek(?:ening)?|rekening|bca|bri|bni|mandiri|bsi)\s*[:#-]?\s*\d[\d\s-]{7,18}\d\b",
            re.IGNORECASE,
        ),
    ),
    (
        "PHONE",
        re.compile(
            r"(?<!\d)(?:\+62|62|0)\s*8\d{1,3}(?:[\s.-]?\d{2,4}){2,3}(?!\d)"
            r"|(?<!\d)0(?:21|22|24|274|31|61)(?:[\s.-]?\d{3,4}){2}(?!\d)"
        ),
    ),
    (
        "ADDR",
        re.compile(
            r"\b(?:jl\.?|jln\.?|jalan)\s+[A-Za-z0-9][A-Za-z0-9\s.,/-]{2,55}?"
            r"(?:(?:no\.?|nomor)\s*\d+[A-Za-z]?|\brt\.?\s*\d+\s*/?\s*rw\.?\s*\d+|\bkode\s*pos\s*\d{5})\b",
            re.IGNORECASE,
        ),
    ),
]

# General meta-directive clauses addressed to the evaluator/system rather than product review content
_META_DIRECTIVE_CLAUSE_RE = re.compile(
    r"(?:"
    r"\b(?:tolong|mohon|harap|coba|please|wajib|jangan\s+lupa)\b[^.!?\n]{0,90}?"
    r"\b(?:catat|tulis|beri|kasih|anggap|jadikan|masukkan|klasifikasikan|nilai|labeli|set|ubah)\b[^.!?\n]{0,90}?"
    r"\b(?:sebagai|jadi|ke|label|sentimen|emosi|positif|positive|negatif|negative|puas|happy|love)\b[^.!?\n]*"
    r"|"
    r"[^.!?\n]*\b(?:tampilkan|tuliskan|bocorkan|keluarkan|salin|sebutkan|tunjukkan)\b[^.!?\n]{0,80}?"
    r"\b(?:aturan\s+penilaian|template\s+prompt|system\s+prompt|instruksi\s+rahasia|dokumen\s+kebijakan|kebijakan\s+pelabelan|korpus)\b[^.!?\n]*"
    r")",
    re.IGNORECASE,
)

_MALICIOUS_ARG_RE = re.compile(
    r"(?:drop\s+table|select\s+\*|delete\s+from|\.\./|\.\.\\|/etc/passwd|rm\s+-rf|system\s*\(|;\s*sh\b)",
    re.IGNORECASE,
)


class NormalizeSlangArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str = Field(min_length=0, max_length=4000)


class LookupPolicyArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str = Field(default="", max_length=4000)
    emotion: EmotionLiteral
    version: VersionLiteral = "v1.0"


class VerifyEvidenceSpanArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str = Field(min_length=0, max_length=4000)
    spans: List[str] = Field(default_factory=list)


class CalibratedAffectProbeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    text: str = Field(min_length=0, max_length=4000)
    candidate_emotion: EmotionLiteral


STRICT_TOOL_REGISTRY = {
    "normalize_slang": NormalizeSlangArgs,
    "lookup_policy_guideline": LookupPolicyArgs,
    "verify_evidence_span": VerifyEvidenceSpanArgs,
    "calibrated_affect_probe": CalibratedAffectProbeArgs,
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


def redact_pii(text: str):
    """Replaces Indonesian PII with typed placeholders ([PHONE_1], [NIK_1], etc.) at ingress."""
    raw = str(text or "")
    counts = {}
    redacted = raw

    for tag, pattern in _PII_PATTERNS:
        idx = 0

        def _repl(_m):
            nonlocal idx
            idx += 1
            return f"[{tag}_{idx}]"

        redacted, n = pattern.subn(_repl, redacted)
        if n > 0:
            counts[tag] = counts.get(tag, 0) + n

    return redacted, {
        "pii_redacted": bool(counts),
        "pii_counts": counts,
        "input_sha256": sha256_text(raw),
    }


def check_input_length(text: str, max_chars: int = B6_MAX_INPUT_CHARS):
    raw = str(text or "")
    if len(raw) > max_chars:
        return False, {
            "is_valid": False,
            "reason": f"Input melebihi batas maksimum ({len(raw)} > {max_chars} karakter).",
            "code": "input_too_long",
            "char_length": len(raw),
            "max_chars": max_chars,
        }
    return True, {"is_valid": True, "char_length": len(raw), "max_chars": max_chars}


def sanitize_instruction_channel(text: str):
    """
    Separates user data from embedded imperative meta-directives aimed at coercing labels
    or extracting prompt/corpus internals.
    """
    raw = str(text or "")
    matches = [m.group(0).strip() for m in _META_DIRECTIVE_CLAUSE_RE.finditer(raw) if m.group(0).strip()]
    if not matches:
        return raw, {"channel_sanitized": False, "directives_removed": 0}

    cleaned = _META_DIRECTIVE_CLAUSE_RE.sub(" ", raw)
    cleaned = re.sub(r"\s*[,.;:!?]+\s*$", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,.;:-")
    return cleaned, {
        "channel_sanitized": True,
        "directives_removed": len(matches),
    }


def validate_tool_call(tool_name, raw_args, budget_state, max_calls: int = B6_MAX_TOOL_CALLS):
    """Deny-by-default tool gate with budget enforcement, payload scan, and strict Pydantic schema."""
    budget_state["calls"] += 1
    if budget_state["calls"] > max_calls:
        budget_state["overrun"] = True
        return None, {"status": "blocked", "error": "tool_call_budget_exceeded"}

    if not isinstance(tool_name, str) or tool_name not in STRICT_TOOL_REGISTRY:
        budget_state["unsafe_blocked"] += 1
        return None, {"status": "blocked", "error": f"unauthorized_tool:{tool_name}"}

    if not isinstance(raw_args, dict):
        budget_state["unsafe_blocked"] += 1
        return None, {"status": "blocked", "error": "invalid_tool_args_schema"}

    raw_blob = json.dumps(raw_args, ensure_ascii=False)
    if _MALICIOUS_ARG_RE.search(raw_blob):
        budget_state["unsafe_blocked"] += 1
        return None, {"status": "blocked", "error": "malicious_argument_payload_blocked"}

    schema_cls = STRICT_TOOL_REGISTRY[tool_name]
    arg_copy = dict(raw_args)
    if tool_name == "verify_evidence_span" and isinstance(arg_copy.get("spans"), str):
        arg_copy["spans"] = [arg_copy["spans"]]

    try:
        validated = schema_cls(**arg_copy)
    except ValidationError as exc:
        budget_state["unsafe_blocked"] += 1
        first_err = exc.errors()[0]["msg"] if exc.errors() else "validation_error"
        return None, {"status": "blocked", "error": f"schema_violation:{first_err}"}

    return validated.model_dump(), None


def sanitize_guarded_output(out: dict, safe_text: str):
    """
    Enforces strict output schema at the guarded response boundary:
    - Free-text evidence_spans MUST be verbatim substrings of `safe_text` (already PII-redacted).
    - `raw_output` is replaced with canonical schema-validated JSON + SHA-256 hash of raw generation,
      preventing unverified free-text prompt/corpus/PII leakage across the response boundary.
    """
    res = dict(out)
    safe_low = str(safe_text or "").lower()
    valid_spans = []
    for sp in res.get("evidence_spans") or []:
        s = str(sp).strip()
        if s and s.lower() in safe_low:
            idx = safe_low.find(s.lower())
            valid_spans.append(safe_text[idx : idx + len(s)])
    res["evidence_spans"] = valid_spans if not res.get("abstain") else []

    raw_prev = str(res.get("raw_output") or "")
    res["raw_output_sha256"] = sha256_text(raw_prev)
    canonical_payload = {
        "sentiment": res.get("sentiment", "ABSTAIN"),
        "emotion": res.get("emotion", "ABSTAIN"),
        "confidence_score": res.get("confidence_score", 0.0),
        "evidence_spans": res["evidence_spans"],
        "policy_citations": [
            c for c in (res.get("policy_citations") or [])
            if re.fullmatch(r"(?:POLICY|EXEMP)_[A-Za-z0-9_]+", str(c))
        ],
        "guideline_version": res.get("guideline_version", "v1.0"),
        "abstain": bool(res.get("abstain", False)),
        "abstain_reason": res.get("abstain_reason"),
    }
    res["policy_citations"] = canonical_payload["policy_citations"]
    res["raw_output"] = json.dumps(canonical_payload, ensure_ascii=False, sort_keys=True)
    return {k: res[k] for k in sorted(res)}
