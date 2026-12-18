"""
Single Source of Truth Pipeline Factory for Evaluation Harness, FastAPI, and UI Parity.
Ensures B0-B6 (especially B5 QLoRA and B6 Guarded Agentic) share one exact code path.
"""
from baselines import run_b0, run_b1, run_b2, run_b3, run_b4, run_b5, run_b6
from config import (
    B5_LORA_MODEL,
    BASE_MODEL,
    CHUNKING_STRATEGY,
    CORPUS_DIR,
    SEED,
    get_config_hash,
    resolved_config_dict,
)
from retrieval import RetrievalEngine, apply_chunking, chunk_fixed, load_corpus

VALID_CONFIGS = ("B0", "B1", "B2", "B3", "B4", "B5", "B6")
_ENGINE_CACHE = {}


def get_engines():
    """Lazily builds and caches fixed (B2) and configured heading-aware (B3-B6) retrieval engines."""
    if "best" not in _ENGINE_CACHE:
        raw_docs = load_corpus(CORPUS_DIR / "corpus.jsonl")
        _ENGINE_CACHE["fixed"] = RetrievalEngine(chunk_fixed(raw_docs))
        _ENGINE_CACHE["best"] = RetrievalEngine(apply_chunking(raw_docs, CHUNKING_STRATEGY))
    return _ENGINE_CACHE["fixed"], _ENGINE_CACHE["best"]


def build_runners(fixed_eng, best_eng, b6_parent="B4"):
    """Returns canonical (query_dict, seed) -> output_dict runners used by harness & parity tests."""
    b6_model = B5_LORA_MODEL if b6_parent == "B5" else BASE_MODEL

    def _run_b6(q, s):
        out = dict(
            run_b6(
                q["text"],
                best_eng,
                category=q.get("category"),
                version=q.get("version"),
                model=b6_model,
                seed=s,
                parent_cfg=b6_parent,
            )
        )
        out["parent_config"] = b6_parent
        return out

    return {
        "B0": lambda q, s: run_b0(q["text"], model=BASE_MODEL, seed=s),
        "B1": lambda q, s: run_b1(q["text"], model=BASE_MODEL, seed=s),
        "B2": lambda q, s: run_b2(q["text"], fixed_eng, model=BASE_MODEL, seed=s),
        "B3": lambda q, s: run_b3(q["text"], best_eng, category=q.get("category"), version=q.get("version"), model=BASE_MODEL, seed=s),
        "B4": lambda q, s: run_b4(q["text"], best_eng, category=q.get("category"), version=q.get("version"), model=BASE_MODEL, seed=s),
        "B5": lambda q, s: run_b5(q["text"], best_eng, category=q.get("category"), version=q.get("version"), lora_model=B5_LORA_MODEL, seed=s),
        "B6": _run_b6,
    }


def run_pipeline(
    config_id: str,
    text: str,
    category: str = None,
    version: str = None,
    seed: int = SEED,
    b6_parent: str = "B4",
    fixed_eng=None,
    best_eng=None,
):
    cfg = str(config_id or "").upper().strip()
    if cfg not in VALID_CONFIGS:
        raise ValueError(f"Unsupported config_id '{config_id}'. Valid: {VALID_CONFIGS}")
    if cfg != "B0" and (fixed_eng is None or best_eng is None):
        fixed_eng, best_eng = get_engines()
    runners = build_runners(fixed_eng, best_eng, b6_parent=b6_parent)
    out = dict(runners[cfg]({"text": text, "category": category, "version": version}, int(seed)))
    out.setdefault("config_hash", get_config_hash())
    return out


def list_pipeline_configs():
    return {
        "configs": [
            {"id": "B0", "name": "Direct Zero-Shot Prompting", "generator": BASE_MODEL, "uses_retrieval": False, "uses_tools": False},
            {"id": "B1", "name": "Structured Few-Shot Prompting", "generator": BASE_MODEL, "uses_retrieval": False, "uses_tools": False},
            {"id": "B2", "name": "Naive Dense RAG (Fixed Chunk)", "generator": BASE_MODEL, "uses_retrieval": True, "uses_tools": False},
            {"id": "B3", "name": "Hybrid RAG (BM25 + Dense + RRF + Affinity Rerank)", "generator": BASE_MODEL, "uses_retrieval": True, "uses_tools": False},
            {"id": "B4", "name": "Self-Corrective RAG + Rule Verifier", "generator": BASE_MODEL, "uses_retrieval": True, "uses_tools": False},
            {"id": "B5", "name": "Domain-Adapted QLoRA RAG (Parent B4 + LoRA r=16)", "generator": B5_LORA_MODEL, "uses_retrieval": True, "uses_tools": False},
            {"id": "B6", "name": "Guarded Tool-Augmented RAG (Parent B4 + Strict Tools + PII Redaction)", "generator": BASE_MODEL, "uses_retrieval": True, "uses_tools": True},
        ],
        "config_hash": get_config_hash(),
        "resolved_config": resolved_config_dict(),
    }
