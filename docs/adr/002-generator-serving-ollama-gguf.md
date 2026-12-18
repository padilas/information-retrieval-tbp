# ADR-002: Local Ollama / GGUF Generator Serving (`SETARA` Substitution)

- **Status:** Accepted (`SETARA` requirement — Section 1.1 & Section 1.2.4)
- **Context:** All team members needed to run reproducible 3-seed evaluations and live UI/API demos of a compact open-weight LLM (`0.5B–3B`) on Windows laptops without dedicated local CUDA GPUs, while QLoRA training (`B5`) was executed on a Google Colab Tesla T4 GPU.
- **Decision:** Standardize local inference on **Ollama** (`http://localhost:11434/api/generate`) serving `qwen2.5:1.5b` (`B0–B4`, `B6`) and `qwen25-prdect-lora` (`B5`, built via portable `models/qwen25_15b_prdect_lora/Modelfile` from the Colab Tesla T4 QLoRA adapter exported to GGUF), with deterministic JSON mode (`format="json"`, `temperature=0.1`, explicit `seed`).
- **Alternatives Considered:** (1) HuggingFace `transformers` + `bitsandbytes` directly on local CPU (unsupported/extremely slow 4-bit NF4 on Windows CPU); (2) `vLLM` (Linux/CUDA-centric, unavailable on team Windows laptops).
- **Consequences:**
  - *Positive:* Consistent local HTTP execution across `harness.py`, Streamlit `src/app.py`, and FastAPI `src/api.py`; portable `Modelfile` without hardcoded user paths.
  - *Caveat:* GGUF quantization used by Ollama differs from Colab 4-bit NF4 training precision, introducing a minor quantization confound between training and local serving (documented in `LIMITATIONS.md`). Synthetic fallback (`serving_fallback.py`) is strictly disabled (`ALLOW_FALLBACK=false`) in evaluation.
- **Evidence:** `models/qwen25_15b_prdect_lora/training_log.json`, `models/qwen25_15b_prdect_lora/Modelfile`, `src/pipeline_factory.py`.
