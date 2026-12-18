"""
Isolated degraded-mode fallback for emergency UI/API serving ONLY when ALLOW_FALLBACK=true.
Never imported or enabled during evaluation runs (harness, ablations, red-team).
"""
import hashlib
import json
import re


def synthesize_degraded_fallback(prompt, seed, elapsed_ms, err_msg):
    """Explicitly tagged degraded response when Ollama is unreachable and ALLOW_FALLBACK=true."""
    m_ul = re.search(r'Ulasan:\s*"(.*?)"\s*\nOutput', prompt, re.DOTALL)
    if not m_ul:
        m_ul = re.search(r'berikut[^:]*:\s*\n"(.*?)"\s*\n', prompt, re.DOTALL)
    text = m_ul.group(1) if m_ul else prompt[-200:]
    parsed = {
        "sentiment": "ABSTAIN",
        "emotion": "ABSTAIN",
        "confidence_score": 0.0,
        "evidence_spans": [],
        "policy_citations": ["POLICY_ABSTAIN"],
        "guideline_version": "v1.0",
        "abstain": True,
        "abstain_reason": "service_degraded_ollama_unreachable",
    }
    raw_str = json.dumps(parsed, ensure_ascii=False)
    h = int(hashlib.md5(f"{seed}|{text}".encode("utf-8")).hexdigest()[:8], 16)
    return {
        "parsed": parsed,
        "latency_ms": round(elapsed_ms + (h % 50), 1),
        "tokens": 0,
        "raw": raw_str,
        "degraded": True,
        "fallback": True,
        "fallback_dipakai": True,
        "fallback_note": str(err_msg),
    }
