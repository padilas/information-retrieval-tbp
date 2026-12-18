# ADR-003: Dual Serving Stack — Streamlit UI + FastAPI REST Service (`SETARA` Target 8)

- **Status:** Accepted (`SETARA` & Target 8 requirement — UI and testable API + logs)
- **Context:** Target 8 mandates a testable UI **and** REST API with structured logging and explicit fallback handling. Earlier commits only provided a Streamlit dashboard (`src/app.py`) and suffered from code-path divergence between `harness.py` (`B5` via Ollama LoRA) and `baselines.py::run_b5` (`B5` via `BASE_MODEL` + sklearn LR override).
- **Decision:**
  1. Introduce `src/pipeline_factory.py` as the **single source of truth** for `B0–B6` execution, aligning `baselines.run_b5` (used by `src/app.py`), `src/harness.py`, and `src/api.py` onto the exact same Ollama `qwen25-prdect-lora` pipeline.
  2. Serve programmatic requests via **FastAPI** (`src/api.py`: `POST /v1/classify`, `GET /healthz`, `GET /v1/configs`, `GET /v1/trace/{request_id}`) writing PII-redacted JSONL traces to `results/logs/api_requests.jsonl`.
  3. Preserve **Streamlit** (`src/app.py`) unmodified for interactive visual exploration, clause breakdown, and side-by-side baseline comparison.
- **Alternatives Considered:** React/Next.js frontend (unnecessary build complexity for a Python IR research project); Streamlit-only without REST API (violates Target 8).
- **Consequences:** Full compliance with Target 8, zero UI regressions for teammates' Streamlit dashboard, and automated parity verification via `tests/test_serving_and_guardrails.py`.
