# Offline Scientific Audit & Error Isolation (`locked-test-v1`, Read-Only)

## 1. Macro-F1 + 95% Item-Bootstrap CI (`n=120`, 2,000 resamples)
| Config | Emotion Macro-F1 (95% CI) | Sentiment Macro-F1 (95% CI) | Answerable-100 Emo F1 | Seed s1=s2 |
|---|---:|---:|---:|---:|
| **B0** | 0.1856 [0.1564, 0.2181] | 0.4716 [0.4275, 0.5249] | 0.2913 | 109/120 |
| **B1** | 0.4631 [0.3883, 0.5290] | 0.8703 [0.7951, 0.9320] | 0.4006 | 110/120 |
| **B2** | 0.3971 [0.3263, 0.4666] | 0.7111 [0.6172, 0.7963] | 0.3791 | 104/120 |
| **B3** | 0.4739 [0.3757, 0.5626] | 0.6337 [0.5468, 0.7191] | 0.5252 | 106/120 |
| **B4** | 0.6283 [0.5369, 0.7026] | 0.8820 [0.8127, 0.9383] | 0.5907 | 120/120 |
| **B5** | 0.6293 [0.5379, 0.7028] | 0.8893 [0.8214, 0.9447] | 0.5919 | 120/120 |
| **B6** | 0.6194 [0.5281, 0.6941] | 0.8748 [0.8036, 0.9314] | 0.5801 | 120/120 |
| **Classical LR + Gate (No LLM)** | 0.6133 [0.5278, 0.6907] | 0.8748 [0.8036, 0.9314] | 0.5952 | deterministic |
| **B4 Raw LLM (Pre-Verifier)** | 0.4864 [0.3855, 0.5738] | — | — | — |

## 2. Paired Bootstrap Significance Tests (2,000 resamples)
| Comparison (B - A) | Delta Macro-F1 | 95% CI of Delta | p-value (2-sided) | Significant (p<0.05)? |
|---|---:|---:|---:|:---:|
| `B4_vs_B5_emotion` | +0.0010 | [-0.0014, +0.0058] | 0.9160 | NO |
| `B4_vs_B6_emotion` | -0.0089 | [-0.0301, +0.0000] | 0.7230 | NO |
| `B3_vs_B4_emotion` | +0.1544 | [+0.0701, +0.2343] | 0.0000 | YES |
| `B1_vs_B3_sentiment` | -0.2366 | [-0.3105, -0.1587] | 0.0000 | YES |
| `Classical_LR_vs_B4_emotion` | +0.0151 | [-0.0279, +0.0616] | 0.5690 | NO |
| `B4_RawLLM_vs_B4_Verified_emotion` | +0.1419 | [+0.0668, +0.2177] | 0.0000 | YES |

## 3. Per-Class Emotion F1 on Locked Test (`B1`, `B3`, `B4`, `B5`, `B6`, `Classical LR`)
| Label | Support | B1 | B3 | B4 | B5 | B6 | Classical LR+Gate |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Happy** | 22 | 0.6400 | 0.7037 | 0.8085 | 0.8261 | 0.8085 | 0.8085 |
| **Love** | 17 | 0.3902 | 0.7027 | 0.8000 | 0.8000 | 0.7586 | 0.7586 |
| **Sadness** | 40 | 0.7045 | 0.4643 | 0.5538 | 0.5538 | 0.5538 | 0.5538 |
| **Fear** | 6 | 0.0000 | 0.1818 | 0.2727 | 0.2609 | 0.2609 | 0.1905 |
| **Anger** | 15 | 0.2105 | 0.4138 | 0.5185 | 0.5185 | 0.5185 | 0.5517 |
| **ABSTAIN** | 20 | 0.8333 | 0.3774 | 0.8163 | 0.8163 | 0.8163 | 0.8163 |

## 4. Calibration (Heuristic vs Dev-Fitted Temperature Scaling on Test)
| Config | Raw ECE | Raw Brier | Temp (fit on Dev) | Calibrated ECE | Calibrated Brier |
|---|---:|---:|---:|---:|---:|
| **B4** | 0.3079 | 0.3154 | 1.93 | 0.1922 | 0.2582 |
| **B5** | 0.3071 | 0.3169 | 1.90 | 0.1893 | 0.2600 |
| **B6** | 0.3283 | 0.3283 | 1.93 | 0.2116 | 0.2671 |

## 5. Ambiguity-Aware Evaluation (`disagreement_log.json` Human Conflict Slice)
| Config | Strict Macro-F1 | Ambiguity-Aware Macro-F1 | Conflict Slice Strict Acc | Conflict Slice Relaxed Acc |
|---|---:|---:|---:|---:|
| **B1** | 0.4631 | 0.5372 | 0.3636 | 0.7576 |
| **B3** | 0.4739 | 0.5061 | 0.3636 | 0.4848 |
| **B4** | 0.6283 | 0.6745 | 0.4848 | 0.6667 |
| **B5** | 0.6293 | 0.6752 | 0.4848 | 0.6667 |
| **B6** | 0.6194 | 0.6650 | 0.4848 | 0.6667 |

## 6. Root-Cause Error Isolation (`B4` Errors on Locked Test) & RAG Diagnostics
- Total `B4` emotion errors: **41 / 120**
  - `source`: **6** (14.6%)
  - `prompt`: **1** (2.4%)
  - `retrieval`: **25** (61.0%)
  - `adaptation`: **0** (0.0%)
  - `reasoning`: **0** (0.0%)
  - `tool`: **9** (22.0%)
- **B2/B3 Degradation Evidence:** `B2` span contamination = **69.0%**, `B3` policy slot crowding = **20.2%** of top-k slots.
- **Train-Test Near-Duplicate Check:** exact normalized overlap = **0**, `e5-small` cosine >= 0.98 = **1** / 100.
- **Full OOD (`n=194` rows) Classical LR Reference:** Emotion Macro-F1 = **0.4026** (support: `{'Happy': 100, 'Love': 94}`).
