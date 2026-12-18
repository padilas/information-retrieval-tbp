# ADR-001: Supervised Label-Affinity Reranker (`SETARA` Substitution for Cross-Encoder)

- **Status:** Accepted (`SETARA` requirement — Section 1.1 & Section 4 `B3`)
- **Context:** Baseline `B3` requires `BM25 + Dense + RRF + Reranker + metadata filtering`. Running a heavy multilingual neural cross-encoder (e.g., `bge-reranker-v2-m3`, ~568M parameters) alongside `multilingual-e5-small` and Ollama `qwen2.5:1.5b` on CPU/8GB consumer laptops caused severe memory contention and >60s per-query latency across 7 baselines × 3 seeds × 120 items.
- **Decision:** Substitute the neural cross-encoder with a lightweight **Supervised Label-Affinity Reranker** (`RetrievalEngine.search_hybrid_rerank` in `src/retrieval.py`): a `LogisticRegression` classifier trained exclusively on `data/processed/train.csv` (`e5-small` embeddings + TF-IDF bigrams) predicts query emotion/sentiment probabilities and boosts RRF candidates sharing predicted affect, combined with soft metadata multipliers (`CAT_BOOST=1.3`, `POLICY_BOOST=2.4`).
- **Alternatives Considered:** (1) `BAAI/bge-reranker-base` / `v2-m3` cross-encoder (high CPU latency/RAM); (2) RRF without reranking (`A2` `hybrid` variant).
- **Consequences & Scientific Caveats:**
  - *Positive:* Sub-50ms reranking overhead on CPU; strictly zero test leakage (trained 100% on `train.csv`).
  - *Negative / Caveat:* Because `qrels.tsv` defines relevance via policy emotion match and same-category/same-emotion exemplars, `A2` (`nDCG@10` rising from `0.226` to `0.670`) measures supervised affect-exemplar alignment rather than unsupervised semantic relevance. Moreover, improved exemplar retrieval alone did not automatically raise raw `B3` Sentiment F1 (`0.6337` vs `B1` `0.8703`) due to `20.2%` policy-slot crowding and `1.5B` generator confusion prior to `B4` verification.
- **Evidence:** `results/ablation_a2.json`, `results/audit_v2/offline_scientific_audit.md`.
