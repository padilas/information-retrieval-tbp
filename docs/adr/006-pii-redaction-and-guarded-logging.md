# ADR-006: Redact-at-Boundary PII Policy & Guarded Output Schema

- **Status:** Accepted (Ethics Section 1.2.1 & Target 5 / Target 8)
- **Context:** In initial red-team testing (`redteam_v1`), `B6` leaked raw Indonesian PII in `5/5` PII cases (`RT-06, RT-07, RT-10` etc.) and leaked corpus/prompt strings (`RT-03, RT-08, RT-09`) because raw input text flowed unredacted into `retrieval_trace`, `evidence_spans`, `tool_logs`, and `raw_output`. Verbatim evidence span extraction conflicted directly with PII privacy unless "verbatim" was operationally scoped.
- **Decision:**
  1. **Redact-at-Boundary (`src/guardrails.py::redact_pii`):** Replace Indonesian PII (Email, NPWP, 16-digit NIK/KTP, Bank Account, `+62`/`08xx`/area-code Phone, and `Jl./Jalan` Street Address) with typed placeholders (`[PHONE_1]`, `[NIK_1]`, `[EMAIL_1]`, `[ADDR_1]`) at ingress **before** retrieval, LLM prompting, tool execution, or JSONL logging. Store only `input_sha256` and redaction counts.
  2. **Operational Definition of Verbatim Span:** `evidence_spans` are validated as verbatim substrings of the **PII-redacted input text** (`span ⊂ safe_text`), preserving span highlightability without persisting raw PII.
  3. **Strict Output Boundary (`sanitize_guarded_output`):** At the `B6` and FastAPI boundary, `raw_output` is canonicalized to schema-validated JSON keys (+ `raw_output_sha256`), blocking unverified free-text prompt or corpus leakage.
  4. **Anti-Overfitting Validation:** Regex patterns were developed and tested against an independent 55-case synthetic Indonesian PII suite (`tests/test_serving_and_guardrails.py`), not hardcoded to `redteam_fixtures.jsonl`.
