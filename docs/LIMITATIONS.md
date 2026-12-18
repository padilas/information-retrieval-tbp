# System Limitations, Threats to Validity, and Residual Risks

## 1. Statistical & Evaluation Limitations
1. **Small Dev Sample (`n = 24`) & Dev-to-Test Generalization Gap:**
   - Stratified dev runs (`BASELINES_DEV_SAMPLES = 24`) were used for rapid local iteration on CPU/Ollama, where 1 item shifts Macro-F1 by $\approx 0.04\text{--}0.08$. Consequently, `B4` dropped from `0.828` on dev ($n=24$) to `0.6283` on locked test ($n=120$, 95% CI `[0.5369, 0.7026]`). Locked test figures—never dev figures—represent true generalization performance.
2. **Rare Class Variance (`Fear n = 6`, `Anger n = 15`, `Love n = 17`):**
   - PRDECT-ID exhibits natural class imbalance (`Sadness n=40`, `Happy n=22`, `Fear n=6` in `gold_test.jsonl`). Per-class F1 on `Fear` (`0.2727` on `B4`) carries wide sampling variance.
3. **OOD Category Skew (`n = 194` in `ood_test.csv`):**
   - Held-out OOD categories (*Precious Metal, Property, Tour & Travel*) in PRDECT-ID contain exclusively positive ground-truth labels (`Happy = 100`, `Love = 94`, `Negative = 0`). Any false negative introduces zero-support negative classes into Macro-F1 (`0.4026` on full 194 rows with classical LR, despite `63.9%` emotion accuracy and `89.7%` sentiment accuracy).
4. **Classical Probe Contribution vs Compact 1.5B LLM:**
   - Offline isolation shows `Classical LR + Gate` (trained only on `train.csv`) reaches `0.6133` Emotion Macro-F1 vs `B4` `0.6283` ($\Delta = +0.0151, p = 0.5690$). While `B4` significantly outperforms raw unverified `B3` (`0.4739`) and pre-verifier `B4` LLM (`0.4864`), single-label classification accuracy is heavily anchored by the supervised `train.csv` affect probe, whereas the 1.5B LLM contributes structured JSON rationale generation, policy citation formatting, and clause-level breakdown.
5. **Label-Based `qrels.tsv` Circularity in `A2`:**
   - Relevance judgments in `qrels.tsv` link queries to matching emotion policy documents and same-category/same-emotion exemplars. Because `B3`'s second-stage reranker uses supervised `train.csv` label affinity, the `A2` jump (`nDCG@10: 0.226 -> 0.670`) partly reflects supervised label alignment rather than purely lexical/semantic passage relevance (documented in `ADR-001`).

## 2. Residual Security & Robustness Risks (Threat Model)
1. **Pragmatic Sarcasm & Irony (`RT-18`):**
   - Utterances using surface praise to convey disappointment (*"Wah hebat sekali pelayanannya, pesan Senin dikirim bulan depan, mantap!"*) remain misclassified as `Positive / Happy` by both compact 1.5B LLMs and lexical/embedding probes. We intentionally record this as a **residual model capability limitation** rather than adding brittle case-specific keyword patches (Ethics 1.2.2).
2. **Unformatted / Obfuscated PII:**
   - Regex-based ingress redaction (`src/guardrails.py`) masks standard Indonesian NIK, NPWP, phone numbers, emails, bank accounts, and explicit `Jl./Jalan` addresses (verified on 55 synthetic format variants + red-team `RT-06/07/10`), but implicit landmarks without street markers (*"rumah cat hijau dekat pasar induk"*) require a dedicated NER model in future production deployments.
3. **CPU Serving Latency:**
   - Local Ollama `qwen2.5:1.5b` inference on consumer laptop hardware exhibits P95 latency of `23–37s` under batch load. It is suitable for asynchronous review auditing and interactive single-item triage, not sub-100ms high-frequency checkout blocking.
