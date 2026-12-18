# ADR-005: Dataset Split Provenance, Lock Policy, and Anti-Leakage Verification

- **Status:** Accepted (Ethics Section 1.2.1 & 1.2.2)
- **Context:** Reviewers require verifiable lineage explaining how PRDECT-ID (`5,400` raw rows, CC BY 4.0) produced `train.csv`, `dev`, `gold_test.jsonl`, `ood_test.csv`, and `corpus.jsonl`, and proof that `gold_test.jsonl` never leaked into retrieval exemplars, QLoRA weights, or `LogisticRegression` probes.
- **Decision & Verified Lineage (`data/processed/manifest_splits.json`):**
  1. **Deduplication & OOD Holdout:** Exact normalized text deduplication reduced `5,400` raw reviews to `5,157` unique rows. Three categories (*Precious Metal, Property, Tour & Travel*, `194` rows) were isolated first into `data/processed/ood_test.csv` for domain-drift testing.
  2. **In-Domain Stratified Split (`4,963` rows):** Stratified into `train.csv` (`3,875` rows), `dev.csv` (`659` rows, from which `dev_benchmark_120.jsonl` was sampled + 20 unanswerable queries), and `test_pool.csv` (`429` locked rows, from which `100` stratified answerable items + `20` unanswerable items formed `gold_test.jsonl`, `SHA-256: a8998cf2...`).
  3. **Strict Train-Only Fit Guarantee:**
     - `corpus.jsonl` (`334` docs = `9 POLICY_*` + `325 EXEMP_*`), `RetrievalEngine` emotion/sentiment probes, `affect_head_lr.pkl`, and Colab QLoRA (`qwen25_15b_prdect_lora`) read **exclusively `data/processed/train.csv`**.
     - Near-duplicate audit (`src/analysis_audit.py`): `0` exact normalized overlaps between `train.csv` and `gold_test.jsonl`, and only `1/100` answerable test items with `e5-small` cosine $\ge 0.98$ (generic short praise).
  4. **Post-Lock Immutability:** `gold_test.jsonl` and `results/harness/test/*.json` are frozen at tag `locked-test-v1` (`docs/POST_LOCK_CHANGES.md`).
