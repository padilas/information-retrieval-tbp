# Post-Lock Change Ledger (`locked-test-v1`)

- **Locked Evaluation Baseline Commit:** `7cbbfce` (tagged `locked-test-v1`; test runs generated at `0a2932c`)
- **Locked Benchmark:** `data/benchmark/gold_test.jsonl` (`SHA-256: a8998cf2580b5a26ce84bf6ac25679dde00a679bbec3163773e7c0da94fbd624`)
- **Policy:** `gold_test.jsonl` and `results/harness/test/B*_seed*.json` are strictly **read-only**. Zero thresholds, model weights, prompts, or retrieval parameters were tuned on `gold_test.jsonl`.

## Recorded Post-Lock Engineering & Audit Additions (`feat/serving-guardrails`)

| Change | Files | Reason | Impact on Locked Test Numbers |
|---|---|---|---|
| **1. Config & Reproducibility Alignment** | `src/config.py`, `.env.example`, `configs/locked_run.yaml`, `Modelfile` | Aligned code defaults with actual locked test manifest (`corpus_v4`, `TOP_K=5`, `MAX_CTX_CHARS=2800`, `B5_LORA_MODEL=qwen25-prdect-lora`) and removed hardcoded host path in `Modelfile`. | **None** (matches exact parameters already used in `results/harness/test/*.json`). |
| **2. Single Pipeline Factory & `B5` Sync** | `src/pipeline_factory.py`, `src/baselines.py`, `src/harness.py`, `src/advanced_rag.py` | Fixed live-demo `B5` desynchronization so `baselines.run_b5`, Streamlit UI, FastAPI, and `harness.py` all invoke Ollama `qwen25-prdect-lora` without sklearn override. Renamed `lora_domain_head` to `affect_head_lr`. | **None** (`harness.py` already evaluated `qwen25-prdect-lora` without sklearn override). |
| **3. Fallback Isolation** | `src/serving_fallback.py`, `src/baselines.py`, `src/harness.py` | Removed `_SynthesizeBaseFallback` from `baselines.py`; disabled by default (`ALLOW_FALLBACK=false`) and added writer assertion rejecting degraded outputs in `harness.py`. | **None** (`fallback_dipakai=false` verified across all locked runs). |
| **4. Architectural Guardrails (`B6` & API)** | `src/guardrails.py`, `src/advanced_rag.py`, `src/baselines.py` | Added ingress Indonesian PII redaction, Pydantic strict tool schema allowlist (`extra="forbid"`), input length cap (`2000` chars), meta-directive channel separation, and output boundary schema validation. | **None on clean locked test**; evaluated separately on 20 security cases (`redteam_v1` vs `redteam_v2`). |
| **5. FastAPI Serving & Structured Logging** | `src/api.py`, `tests/test_serving_and_guardrails.py` | Added REST endpoints (`/healthz`, `/v1/configs`, `/v1/classify`, `/v1/trace/{request_id}`) and PII-redacted JSONL logs (`results/logs/api_requests.jsonl`) to satisfy Target 8. | **None** (serving & observability layer). |
| **6. Offline Scientific Audit** | `src/analysis_audit.py`, `results/audit_v2/*` | Computed per-class F1, 95% item-bootstrap CIs, paired bootstrap tests, classical LR baseline, ECE/Brier calibration, ambiguity-aware F1, near-duplicate check, and B4 root-cause error taxonomy directly from read-only test outputs. | **Read-only** statistical & diagnostic reporting. |
