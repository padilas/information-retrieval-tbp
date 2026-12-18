# ADR-004: Pre-Declared Configuration Selection & Tie-Break Rules (Anti-Cherry-Picking)

- **Status:** Accepted (Ethics Section 1.2.2 — Anti-cherry-picking)
- **Context:** Controlled ablations (`A1–A7`) on small dev slices ($n=20\text{--}24$) frequently yielded differences smaller than the sampling noise ($\pm 0.08$ Macro-F1). Using `>=` tie-breaks toward more complex variants risks complexity bias unless justified transparently.
- **Decision & Operational Audit of Past Selections:**
  1. **Rule Going Forward (Parsimony Principle):** When two variants differ by less than statistical noise (95% paired bootstrap CI crosses 0), select the **simpler / lower-token** configuration unless a non-F1 structural invariant (e.g., policy document integrity or security) requires otherwise.
  2. **`A1` Chunking (`fixed` `0.673` vs `heading_aware` `0.670` nDCG@10):** `heading_aware` was used in `B3–B6` because the `0.003` nDCG difference is within noise on short reviews (~100 chars), whereas `heading_aware` preserves `POLICY_*` guideline sections intact without mid-rule truncation. `results/ablation_a1.json` is kept unmodified as historical record.
  3. **`A4 -> B6` Parent Selection (`B4` vs `B5`):** On dev ($n=24$), `B4` and `B5` tied (`0.828`). Applying parsimony, **`B4` (base generator without adapter)** was selected as `B6`'s parent (`--b6-parent B4`), which locked test later confirmed (`B4=0.6283` vs `B5=0.6293`, $p=0.916$).
  4. **`A5` (`with_tools` vs `no_tools`) & `A6` (`adaptive` vs `fixed`):** Both tied on dev F1 (`0.828`), with `adaptive` consuming `+15%` tokens/F1 (`973` vs `850`). We explicitly report in our conclusions that **adaptive retry and tool post-processing did NOT yield statistically significant F1 gains**, and justify `B6` solely for its **security/privacy guardrails** (`redteam_v2`), not accuracy improvement.
- **Evidence:** `results/ablation_a1.json`..`ablation_a7.json`, `results/audit_v2/offline_scientific_audit.md`.
