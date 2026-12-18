# Evidence-Aware Sentiment & Emotion Analysis on Indonesian Product Reviews (PRDECT-ID)

**Final Programming Project (TBP) — Information Retrieval & Frontier LLM Engineering (Use Case B)**

Compact open-weight RAG, QLoRA, and Guarded Tool-Augmented Pipeline for informal/code-mixed Indonesian e-commerce product reviews, built on **PRDECT-ID** (`CC BY 4.0`, DOI: `10.17632/595343f2c5.1`) with `qwen2.5:1.5b` (Ollama) and `intfloat/multilingual-e5-small`.

---

## 1. Architecture Ladder (`B0`–`B6`) & Controlled Ablations (`A1`–`A7`)

| ID | System Configuration | Generator | Key Mechanism | Locked Test Emotion Macro-F1 (95% CI) | Locked Test Sentiment Macro-F1 (95% CI) |
|---|---|---|---|---:|---:|
| **B0** | Direct Zero-Shot Prompting | `qwen2.5:1.5b` | Raw JSON prompt, no retrieval | `0.1856` `[0.1564, 0.2181]` | `0.4716` `[0.4275, 0.5249]` |
| **B1** | Structured Few-Shot Prompting | `qwen2.5:1.5b` | Role + abstain rules + 3 exemplars | `0.4631` `[0.3883, 0.5290]` | `0.8703` `[0.7951, 0.9320]` |
| **B2** | Naive Dense RAG | `qwen2.5:1.5b` | Fixed chunking + `e5-small` dense top-5 | `0.3971` `[0.3263, 0.4666]` | `0.7111` `[0.6172, 0.7963]` |
| **B3** | Hybrid RAG + Affinity Rerank | `qwen2.5:1.5b` | Heading-aware + BM25 + Dense + RRF + supervised affinity rerank | `0.4739` `[0.3757, 0.5626]` | `0.6337` `[0.5468, 0.7191]` |
| **B4** | Self-Corrective RAG + Verifier | `qwen2.5:1.5b` | `B3` + query-plan abstain gate + bounded retry ($\le 2$) + span/affect verifier | **`0.6283`** `[0.5369, 0.7026]` | `0.8820` `[0.8127, 0.9383]` |
| **B5** | Domain-Adapted QLoRA RAG | `qwen25-prdect-lora` | `B4` + Colab Tesla T4 4-bit QLoRA ($r=16, \alpha=32$, 1 epoch on `train.csv`) | **`0.6293`** `[0.5379, 0.7028]` | **`0.8893`** `[0.8214, 0.9447]` |
| **B6** | Guarded Tool-Augmented RAG | `qwen2.5:1.5b` | Parent `B4` + ingress PII redactor + Pydantic strict tool allowlist ($\le 4$ calls) + length/channel/schema guards | `0.6194` `[0.5281, 0.6941]` | `0.8748` `[0.8036, 0.9314]` |
| *Ref* | *Classical LR + Gate (No LLM)* | *None (`train.csv` LR)* | *`e5-small` + word/char TF-IDF `LogisticRegression` + rule abstain gate* | *`0.6133`* *`[0.5278, 0.6907]`* | *`0.8748`* *`[0.8036, 0.9314]`* |

> **Scientific Honesty Note:** See [`docs/CLAIMS.md`](docs/CLAIMS.md), [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md), and [`results/audit_v2/offline_scientific_audit.md`](results/audit_v2/offline_scientific_audit.md) for paired bootstrap tests, calibration (`ECE`/`Brier`), ambiguity-aware evaluation, and root-cause error taxonomy.

---

## 2. Environment & Reproducibility Setup

### Hardware & Software Used
- **QLoRA Training (`B5`):** Google Colab NVIDIA Tesla T4 (`16 GB VRAM`, peak `6,074 MB`, `765.6s`, 4-bit NF4 `bitsandbytes`, `peft` $r=16, \alpha=32$).
- **Local Serving & 3-Seed Evaluation:** Windows 10/11 Python `3.11+`, Ollama local server (`qwen2.5:1.5b` & `qwen25-prdect-lora`), `sentence-transformers` (`intfloat/multilingual-e5-small`).

### Step-by-Step Setup
```powershell
# 1. Copy canonical experiment configuration
Copy-Item .env.example .env

# 2. Pull base generator & register merged QLoRA GGUF in Ollama
#    (Place qwen25_prdect_merged.gguf exported from Colab notebook into models/qwen25_15b_prdect_lora/)
ollama pull qwen2.5:1.5b
Push-Location models/qwen25_15b_prdect_lora
ollama create qwen25-prdect-lora -f Modelfile.lora
Pop-Location
```

### Verify Locked Dataset Split Checksums
- `data/benchmark/gold_test.jsonl` (`120` items: `100` stratified in-domain + `20` unanswerable):
  `SHA-256: a8998cf2580b5a26ce84bf6ac25679dde00a679bbec3163773e7c0da94fbd624`
- Lineage & split counts (`train=3875`, `dev=659`, `test_pool=429`, `ood_test=194`, `corpus=334` docs): see `data/processed/manifest_splits.json` and [`docs/adr/005-locked-split-and-anti-leakage-policy.md`](docs/adr/005-locked-split-and-anti-leakage-policy.md).

---

## 3. Running Serving (UI + REST API), Tests, and Audits

### A. Automated Unit, Guardrail (55 Synthetic PII Cases), and Parity Tests
```powershell
python tests/test_serving_and_guardrails.py
```

### B. FastAPI REST Service & Structured Logging (Target 8)
```powershell
uvicorn src.api:app --host 0.0.0.0 --port 8000
```
- `GET http://localhost:8000/healthz` — Service & Ollama health + `config_hash`
- `GET http://localhost:8000/v1/configs` — Available `B0–B6` pipeline specifications
- `POST http://localhost:8000/v1/classify` — Run inference (`text`, `config_id`, `category`, `version`, `seed`)
- `GET http://localhost:8000/v1/trace/{request_id}` — Retrieve PII-redacted structured execution trace (`results/logs/api_requests.jsonl`)

### C. Streamlit Interactive Dashboard (Target 8)
```powershell
streamlit run src/app.py
```

### D. Offline Scientific Audit & Error Isolation (Read-Only on Locked Test)
```powershell
python src/analysis_audit.py
```
Outputs `results/audit_v2/offline_scientific_audit.md`, `offline_scientific_audit.json`, and `b4_error_taxonomy.csv`.

### E. Evaluation Harness & Red-Team Security Suite
```powershell
# Dev evaluation (3 seeds)
Push-Location src
python harness.py --split dev --configs B0 B1 B2 B3 B4 B5 B6 --b6-parent B4 --seeds 1 2 3

# Red-team 20 adversarial cases (injection, PII leakage, tool misuse, robustness)
python run_redteam.py
Pop-Location
```

---

## 4. Architecture Decision Records (`SETARA` & Governance)
- [`ADR-001`](docs/adr/001-reranker-supervised-affinity-vs-cross-encoder.md): Supervised Label-Affinity Reranker vs Neural Cross-Encoder
- [`ADR-002`](docs/adr/002-generator-serving-ollama-gguf.md): Local Ollama / GGUF Generator Serving
- [`ADR-003`](docs/adr/003-serving-stack-streamlit-and-fastapi.md): Dual Serving Stack — Streamlit UI + FastAPI REST Service & Single Pipeline Factory
- [`ADR-004`](docs/adr/004-config-selection-and-tie-break-rules.md): Pre-Declared Configuration Selection & Tie-Break Rules
- [`ADR-005`](docs/adr/005-locked-split-and-anti-leakage-policy.md): Dataset Split Provenance, Lock Policy, and Anti-Leakage Verification
- [`ADR-006`](docs/adr/006-pii-redaction-and-guarded-logging.md): Redact-at-Boundary Indonesian PII Policy & Guarded Output Schema
- [`docs/CLAIMS.md`](docs/CLAIMS.md) | [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md) | [`docs/POST_LOCK_CHANGES.md`](docs/POST_LOCK_CHANGES.md)
