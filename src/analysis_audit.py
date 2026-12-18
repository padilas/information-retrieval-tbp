"""
Offline Scientific Audit & Root-Cause Error Isolation (Read-Only on Locked Test).

Computes without re-running or tuning on locked test:
1. Per-class Precision/Recall/F1, Support & Confusion Matrices (B0-B6).
2. 95% Item-Level Bootstrap Confidence Intervals & Paired Bootstrap Tests.
3. Pre-declared Classical Non-LLM Baseline (LR on e5-small + TF-IDF trained only on train.csv)
   on locked test (n=120) and full OOD split (n=194).
4. Calibration Metrics (ECE, Multi-class/Binary Brier, Reliability Bins, Risk-Coverage Curve,
   and Dev-fitted Temperature Scaling evaluated on Test).
5. Ambiguity-Aware Evaluation on human annotator conflict slice (disagreement_log.json).
6. Root-Cause Error Isolation Taxonomy (retrieval/reasoning/tool/source/prompt/adaptation)
   for all B4 errors + B2/B3 RAG degradation diagnostics + Train-Test Near-Duplicate check.
"""
try:
    import torch  # noqa: F401
except ImportError:
    pass

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from advanced_rag import check_query_plan, get_or_train_lora_adapter, predict_with_lora_head
from baselines import _extract_json, _normalize
from config import BENCH_DIR, CHUNKING_STRATEGY, CORPUS_DIR, EMBED_MODEL, PROC_DIR, RES_DIR
from ir_metrics import load_jsonl
from retrieval import RetrievalEngine, _encode_cached, apply_chunking, clean_natural, load_corpus

EMO_LABELS = ["Happy", "Love", "Sadness", "Fear", "Anger", "ABSTAIN"]
SENT_LABELS = ["Positive", "Negative", "ABSTAIN"]
CONFIGS = ["B0", "B1", "B2", "B3", "B4", "B5", "B6"]


def macro_f1(y_true, y_pred, labels=None):
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def bootstrap_ci(y_true, y_pred, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    n = len(yt)
    scores = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores[i] = f1_score(yt[idx], yp[idx], average="macro", zero_division=0)
    return {
        "point": round(macro_f1(yt, yp), 4),
        "mean": round(float(scores.mean()), 4),
        "ci95_low": round(float(np.percentile(scores, 2.5)), 4),
        "ci95_high": round(float(np.percentile(scores, 97.5)), 4),
        "half_width": round(float((np.percentile(scores, 97.5) - np.percentile(scores, 2.5)) / 2.0), 4),
    }


def paired_bootstrap(y_true, pred_a, pred_b, n_boot=2000, seed=42):
    """Tests delta = F1(pred_b) - F1(pred_a)."""
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true)
    pa = np.asarray(pred_a)
    pb = np.asarray(pred_b)
    n = len(yt)
    obs_delta = macro_f1(yt, pb) - macro_f1(yt, pa)
    deltas = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        deltas[i] = (
            f1_score(yt[idx], pb[idx], average="macro", zero_division=0)
            - f1_score(yt[idx], pa[idx], average="macro", zero_division=0)
        )
    p_two_sided = 2.0 * min(float(np.mean(deltas <= 0)), float(np.mean(deltas >= 0)))
    return {
        "delta_b_minus_a": round(float(obs_delta), 4),
        "ci95_low": round(float(np.percentile(deltas, 2.5)), 4),
        "ci95_high": round(float(np.percentile(deltas, 97.5)), 4),
        "p_value_two_sided": round(min(1.0, p_two_sided), 4),
        "significant_at_0_05": bool(np.percentile(deltas, 2.5) > 0 or np.percentile(deltas, 97.5) < 0),
    }


def per_class_report(y_true, y_pred, labels):
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    rows = {}
    for i, lbl in enumerate(labels):
        rows[lbl] = {
            "precision": round(float(p[i]), 4),
            "recall": round(float(r[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }
    return {"per_class": rows, "labels": labels, "confusion_matrix": cm}


def compute_ece_and_brier(correct_flags, confidences, n_bins=5):
    corr = np.asarray(correct_flags, dtype=float)
    conf = np.clip(np.asarray(confidences, dtype=float), 0.0, 1.0)
    brier = float(np.mean((conf - corr) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out = []
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc_b = float(corr[mask].mean())
            conf_b = float(conf[mask].mean())
            ece += (cnt / len(corr)) * abs(acc_b - conf_b)
        else:
            acc_b, conf_b = None, None
        bins_out.append({
            "bin": f"[{lo:.1f}, {hi:.1f}]",
            "count": cnt,
            "accuracy": round(acc_b, 4) if acc_b is not None else None,
            "avg_confidence": round(conf_b, 4) if conf_b is not None else None,
        })
    return {"ece": round(float(ece), 4), "brier": round(brier, 4), "bins": bins_out}


def risk_coverage_curve(correct_flags, confidences):
    corr = np.asarray(correct_flags, dtype=float)
    conf = np.asarray(confidences, dtype=float)
    order = np.argsort(-conf)
    pts = []
    for cov in (0.2, 0.4, 0.6, 0.8, 1.0):
        k = max(1, int(round(cov * len(corr))))
        sel = corr[order[:k]]
        acc = float(sel.mean())
        pts.append({"coverage": cov, "n": k, "selective_accuracy": round(acc, 4), "risk": round(1.0 - acc, 4)})
    return pts


def fit_temperature_platt_1d(dev_correct, dev_conf):
    """1-parameter logit temperature scaling fitted strictly on dev."""
    corr = np.asarray(dev_correct, dtype=float)
    p = np.clip(np.asarray(dev_conf, dtype=float), 1e-4, 1.0 - 1e-4)
    logits = np.log(p / (1.0 - p))
    best_t, best_nll = 1.0, 1e9
    for t in np.linspace(0.25, 8.0, 311):
        scaled = 1.0 / (1.0 + np.exp(-logits / t))
        nll = -float(np.mean(corr * np.log(scaled + 1e-9) + (1.0 - corr) * np.log(1.0 - scaled + 1e-9)))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return round(best_t, 4)


def apply_temperature_1d(conf, temp):
    p = np.clip(np.asarray(conf, dtype=float), 1e-4, 1.0 - 1e-4)
    logits = np.log(p / (1.0 - p))
    return 1.0 / (1.0 + np.exp(-logits / temp))


def load_harness_outputs(split, cfg, seed=1):
    path = RES_DIR / "harness" / split / f"{cfg}_seed{seed}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return {o["query_id"]: o for o in data["outputs"]}, data["metrics"]


def load_qrels_map(path):
    qmap = {}
    with open(path, "r", encoding="utf-8") as f:
        rd = csv.DictReader(f, delimiter="\t")
        for row in rd:
            if int(row["relevance"]) > 0:
                qmap.setdefault(row["query_id"], set()).add(row["doc_id"])
    return qmap


def main():
    out_dir = RES_DIR / "audit_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    gold_test = load_jsonl(BENCH_DIR / "gold_test.jsonl")
    dev_all = load_jsonl(BENCH_DIR / "dev_benchmark_120.jsonl")
    qrels_test = load_qrels_map(BENCH_DIR / "qrels.tsv")
    disagreements = {
        d["query_id"]: d
        for d in json.loads((BENCH_DIR / "disagreement_log.json").read_text(encoding="utf-8"))
    }
    raw_docs = load_corpus(CORPUS_DIR / "corpus.jsonl")
    doc_by_id = {d["doc_id"]: d for d in raw_docs}
    engine = RetrievalEngine(apply_chunking(raw_docs, CHUNKING_STRATEGY))
    lr_bundle = get_or_train_lora_adapter()

    y_true_e = [q["gold_emotion"] for q in gold_test]
    y_true_s = [q["gold_sentiment"] for q in gold_test]

    # 1. Load locked test predictions across B0-B6 (seed 1 + seed agreement check)
    test_preds = {}
    seed_variance = {}
    for cfg in CONFIGS:
        s1, _ = load_harness_outputs("test", cfg, 1)
        s2, _ = load_harness_outputs("test", cfg, 2)
        s3, _ = load_harness_outputs("test", cfg, 3)
        test_preds[cfg] = [s1[q["query_id"]] for q in gold_test]
        ident_12 = sum(s1[q["query_id"]]["emotion"] == s2[q["query_id"]]["emotion"] for q in gold_test)
        ident_13 = sum(s1[q["query_id"]]["emotion"] == s3[q["query_id"]]["emotion"] for q in gold_test)
        seed_variance[cfg] = {
            "exact_label_match_s1_s2": f"{ident_12}/{len(gold_test)}",
            "exact_label_match_s1_s3": f"{ident_13}/{len(gold_test)}",
        }

    # 2. Pre-declared Classical Non-LLM Baseline (LR e5+TF-IDF trained ONLY on train.csv)
    lr_with_gate_e, lr_with_gate_s, lr_confs = [], [], []
    lr_pure_ans_true_e, lr_pure_ans_pred_e = [], []
    for q in gold_test:
        plan = check_query_plan(q["text"])
        emo, sent, conf, _ = predict_with_lora_head(q["text"], engine, lr_bundle)
        if not plan["is_answerable"]:
            lr_with_gate_e.append("ABSTAIN")
            lr_with_gate_s.append("ABSTAIN")
            lr_confs.append(0.95)
        else:
            lr_with_gate_e.append(emo)
            lr_with_gate_s.append(sent)
            lr_confs.append(conf)
        if q["is_answerable"]:
            lr_pure_ans_true_e.append(q["gold_emotion"])
            lr_pure_ans_pred_e.append(emo)

    # Also extract raw unverified LLM predictions inside B4 before verifier override
    b4_raw_llm_e = []
    for o in test_preds["B4"]:
        parsed = _extract_json(o.get("raw_output", ""))
        norm = _normalize(parsed)
        b4_raw_llm_e.append(norm["emotion"])

    # 3. Bootstrap CIs & Per-Class F1
    per_config_stats = {}
    for cfg in CONFIGS:
        pe = [o["emotion"] for o in test_preds[cfg]]
        ps = [o["sentiment"] for o in test_preds[cfg]]
        ans_pe = [o["emotion"] for q, o in zip(gold_test, test_preds[cfg]) if q["is_answerable"]]
        per_config_stats[cfg] = {
            "emotion_bootstrap": bootstrap_ci(y_true_e, pe),
            "sentiment_bootstrap": bootstrap_ci(y_true_s, ps),
            "answerable_100_emotion_f1": round(macro_f1(lr_pure_ans_true_e, ans_pe, labels=EMO_LABELS[:5]), 4),
            "emotion_per_class": per_class_report(y_true_e, pe, EMO_LABELS),
            "sentiment_per_class": per_class_report(y_true_s, ps, SENT_LABELS),
            "seed_agreement": seed_variance[cfg],
        }

    classical_summary = {
        "lr_plus_rule_abstain_120": {
            "emotion_bootstrap": bootstrap_ci(y_true_e, lr_with_gate_e),
            "sentiment_bootstrap": bootstrap_ci(y_true_s, lr_with_gate_s),
            "emotion_per_class": per_class_report(y_true_e, lr_with_gate_e, EMO_LABELS),
        },
        "lr_pure_on_answerable_100_emotion_f1": round(
            macro_f1(lr_pure_ans_true_e, lr_pure_ans_pred_e, labels=EMO_LABELS[:5]), 4
        ),
        "b4_raw_llm_before_verifier_120": bootstrap_ci(y_true_e, b4_raw_llm_e),
    }

    paired_tests = {
        "B4_vs_B5_emotion": paired_bootstrap(
            y_true_e, [o["emotion"] for o in test_preds["B4"]], [o["emotion"] for o in test_preds["B5"]]
        ),
        "B4_vs_B6_emotion": paired_bootstrap(
            y_true_e, [o["emotion"] for o in test_preds["B4"]], [o["emotion"] for o in test_preds["B6"]]
        ),
        "B3_vs_B4_emotion": paired_bootstrap(
            y_true_e, [o["emotion"] for o in test_preds["B3"]], [o["emotion"] for o in test_preds["B4"]]
        ),
        "B1_vs_B3_sentiment": paired_bootstrap(
            y_true_s, [o["sentiment"] for o in test_preds["B1"]], [o["sentiment"] for o in test_preds["B3"]]
        ),
        "Classical_LR_vs_B4_emotion": paired_bootstrap(
            y_true_e, lr_with_gate_e, [o["emotion"] for o in test_preds["B4"]]
        ),
        "B4_RawLLM_vs_B4_Verified_emotion": paired_bootstrap(
            y_true_e, b4_raw_llm_e, [o["emotion"] for o in test_preds["B4"]]
        ),
    }

    # 4. Calibration (Dev -> Test Temperature Scaling + ECE/Brier/Risk-Coverage)
    dev_map = {q["query_id"]: q for q in dev_all}
    calibration = {}
    for cfg in ("B4", "B5", "B6"):
        dev_outs, _ = load_harness_outputs("dev", cfg, 1)
        dev_corr, dev_conf = [], []
        for qid, o in dev_outs.items():
            if qid in dev_map:
                dev_corr.append(int(o["emotion"] == dev_map[qid]["gold_emotion"]))
                dev_conf.append(float(o.get("confidence_score") or 0.5))
        temp = fit_temperature_platt_1d(dev_corr, dev_conf)

        test_corr = [int(o["emotion"] == y) for o, y in zip(test_preds[cfg], y_true_e)]
        test_conf = [float(o.get("confidence_score") or 0.5) for o in test_preds[cfg]]
        scaled_conf = apply_temperature_1d(test_conf, temp)
        calibration[cfg] = {
            "raw_heuristic": compute_ece_and_brier(test_corr, test_conf),
            "dev_fitted_temperature": temp,
            "post_temperature_scaling": compute_ece_and_brier(test_corr, scaled_conf),
            "risk_coverage": risk_coverage_curve(test_corr, scaled_conf),
        }
    lr_corr = [int(p == y) for p, y in zip(lr_with_gate_e, y_true_e)]
    calibration["Classical_LR"] = {
        "raw_prob": compute_ece_and_brier(lr_corr, lr_confs),
        "risk_coverage": risk_coverage_curve(lr_corr, lr_confs),
    }

    # 5. Ambiguity-Aware Evaluation (disagreement_log.json)
    ambiguity_eval = {}
    for cfg in ("B1", "B3", "B4", "B5", "B6"):
        strict_hits, relaxed_hits, ambig_strict, ambig_relaxed, n_ambig = 0, 0, 0, 0, 0
        relaxed_y_true = []
        pe = [o["emotion"] for o in test_preds[cfg]]
        for q, pred in zip(gold_test, pe):
            qid = q["query_id"]
            gold_e = q["gold_emotion"]
            accepted = {gold_e}
            if qid in disagreements:
                n_ambig += 1
                d = disagreements[qid]
                accepted.add(d["annotator_1"]["emotion"])
                accepted.add(d["annotator_2"]["emotion"])
                ambig_strict += int(pred == gold_e)
                ambig_relaxed += int(pred in accepted)
            strict_hits += int(pred == gold_e)
            relaxed_hits += int(pred in accepted)
            relaxed_y_true.append(pred if pred in accepted else gold_e)
        ambiguity_eval[cfg] = {
            "strict_accuracy": round(strict_hits / len(gold_test), 4),
            "ambiguity_aware_accuracy": round(relaxed_hits / len(gold_test), 4),
            "strict_macro_f1": round(macro_f1(y_true_e, pe), 4),
            "ambiguity_aware_macro_f1": round(macro_f1(relaxed_y_true, pe), 4),
            "ambiguous_slice_n": n_ambig,
            "ambiguous_slice_strict_acc": round(ambig_strict / max(1, n_ambig), 4),
            "ambiguous_slice_relaxed_acc": round(ambig_relaxed / max(1, n_ambig), 4),
        }

    # 6. Full OOD Evaluation (all 194 rows of data/processed/ood_test.csv on Classical LR)
    ood_df = pd.read_csv(PROC_DIR / "ood_test.csv")
    ood_true_e = ood_df["Emotion"].astype(str).tolist()
    ood_true_s = ood_df["Sentiment"].astype(str).tolist()
    ood_pred_e, ood_pred_s = [], []
    for txt in ood_df["Customer Review"].astype(str):
        e, s, _, _ = predict_with_lora_head(txt, engine, lr_bundle)
        ood_pred_e.append(e)
        ood_pred_s.append(s)
    ood_full_194 = {
        "n_rows": len(ood_df),
        "categories": ood_df["Category"].value_counts().to_dict(),
        "emotion_support": pd.Series(ood_true_e).value_counts().to_dict(),
        "sentiment_support": pd.Series(ood_true_s).value_counts().to_dict(),
        "classical_lr_emotion_bootstrap": bootstrap_ci(ood_true_e, ood_pred_e),
        "classical_lr_sentiment_bootstrap": bootstrap_ci(ood_true_s, ood_pred_s),
        "classical_lr_accuracy_emotion": round(float(np.mean(np.array(ood_true_e) == np.array(ood_pred_e))), 4),
        "classical_lr_accuracy_sentiment": round(float(np.mean(np.array(ood_true_s) == np.array(ood_pred_s))), 4),
    }

    # 7. B2/B3 vs B1 RAG Degradation Diagnostics & B4 Root-Cause Error Isolation
    rag_diagnostics = {}
    for cfg in ("B1", "B2", "B3", "B4"):
        span_contam, policy_slots, total_slots, top1_match, ans_n = 0, 0, 0, 0, 0
        for q, o in zip(gold_test, test_preds[cfg]):
            spans = o.get("evidence_spans") or []
            if isinstance(spans, str):
                spans = [spans]
            if q["is_answerable"] and spans and not all(str(s).lower() in q["text"].lower() for s in spans):
                span_contam += 1
            rids = o.get("retrieved_ids") or []
            total_slots += len(rids)
            policy_slots += sum(1 for r in rids if str(r).startswith("POLICY_"))
            if q["is_answerable"]:
                ans_n += 1
                ex_emos = [doc_by_id[r]["emotion"] for r in rids if r in doc_by_id and doc_by_id[r].get("emotion")]
                if ex_emos and ex_emos[0] == q["gold_emotion"]:
                    top1_match += 1
        rag_diagnostics[cfg] = {
            "span_contamination_count": span_contam,
            "span_contamination_rate": round(span_contam / max(1, ans_n), 4),
            "policy_slot_crowding_pct": round(policy_slots / max(1, total_slots), 4) if total_slots else 0.0,
            "top1_retrieved_emotion_purity": round(top1_match / max(1, ans_n), 4) if total_slots else None,
        }

    # Root-cause taxonomy across all B4 emotion errors (6 official PDF categories)
    taxonomy_counts = {k: 0 for k in ("source", "prompt", "retrieval", "adaptation", "reasoning", "tool")}
    taxonomy_rows = []
    for q, o, raw_e in zip(gold_test, test_preds["B4"], b4_raw_llm_e):
        gold_e = q["gold_emotion"]
        pred_e = o["emotion"]
        if pred_e == gold_e:
            continue
        qid = q["query_id"]
        rids = o.get("retrieved_ids") or []
        rel_set = qrels_test.get(qid, set())
        qrel_hit = bool(set(rids) & rel_set)
        ret_emos = [doc_by_id[r]["emotion"] for r in rids if r in doc_by_id and doc_by_id[r].get("emotion")]
        maj_ret = max(set(ret_emos), key=ret_emos.count) if ret_emos else None

        if (not q["is_answerable"] and pred_e != "ABSTAIN") or (q["is_answerable"] and pred_e == "ABSTAIN"):
            bucket = "tool"  # deterministic query-plan / verifier abstain gate error
            detail = "check_query_plan / verifier abstain gate false positive or false negative"
        elif qid in disagreements and pred_e in {
            disagreements[qid]["annotator_1"]["emotion"],
            disagreements[qid]["annotator_2"]["emotion"],
        }:
            bucket = "source"  # inherent label ambiguity (matches one human annotator)
            detail = "matches one human annotator in disagreement_log"
        elif raw_e == gold_e and pred_e != gold_e:
            bucket = "adaptation"  # domain LR probe overrode a correct raw LLM prediction
            detail = f"raw LLM predicted {raw_e} (correct) but verifier/LR probe overrode to {pred_e}"
        elif not qrel_hit or (maj_ret and maj_ret != gold_e and pred_e == maj_ret):
            bucket = "retrieval"  # retrieved context lacked qrels or pulled wrong emotion majority
            detail = f"qrel_hit={qrel_hit}, retrieved_majority={maj_ret}"
        elif raw_e == "ABSTAIN":
            bucket = "prompt"  # raw LLM failed JSON / falsely abstained under prompt rules, forcing fallback
            detail = "raw LLM produced ABSTAIN/invalid under RAG prompt; verifier fallback guessed wrong"
        else:
            bucket = "reasoning"  # fine-grained affect nuance (e.g. Sadness vs Anger vs Fear)
            detail = f"fine-grained emotion confusion ({gold_e} vs {pred_e}) despite valid context"

        taxonomy_counts[bucket] += 1
        taxonomy_rows.append({
            "query_id": qid,
            "category": q.get("category", ""),
            "gold_emotion": gold_e,
            "b4_raw_llm": raw_e,
            "b4_final": pred_e,
            "qrel_hit": qrel_hit,
            "retrieved_majority": maj_ret or "",
            "human_conflict": qid in disagreements,
            "root_cause": bucket,
            "explanation": detail,
            "text_preview": q["text"][:110],
        })

    with open(out_dir / "b4_error_taxonomy.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(taxonomy_rows[0].keys()))
        w.writeheader()
        w.writerows(taxonomy_rows)

    # 8. Train-Test Near-Duplicate Provenance Check (e5-small cosine similarity)
    train_df = pd.read_csv(PROC_DIR / "train.csv")
    tr_texts = [clean_natural(t) for t in train_df["Customer Review"].astype(str)]
    te_ans = [q for q in gold_test if q["is_answerable"]]
    te_texts = [clean_natural(q["text"]) for q in te_ans]
    tr_emb = _encode_cached(tr_texts, prefix="query", model_name=EMBED_MODEL)
    te_emb = _encode_cached(te_texts, prefix="query", model_name=EMBED_MODEL)
    sims = te_emb @ tr_emb.T
    max_sims = sims.max(axis=1)
    exact_norm = len(set(t.lower() for t in te_texts) & set(t.lower() for t in tr_texts))
    near_dup_audit = {
        "answerable_test_queries": len(te_ans),
        "train_rows": len(tr_texts),
        "exact_normalized_overlap": exact_norm,
        "cosine_ge_0_98": int(np.sum(max_sims >= 0.98)),
        "cosine_ge_0_95": int(np.sum(max_sims >= 0.95)),
        "median_max_cosine": round(float(np.median(max_sims)), 4),
        "p95_max_cosine": round(float(np.percentile(max_sims, 95)), 4),
    }

    report = {
        "per_config": per_config_stats,
        "classical_non_llm_comparison": classical_summary,
        "paired_bootstrap_tests": paired_tests,
        "calibration": calibration,
        "ambiguity_aware_evaluation": ambiguity_eval,
        "ood_full_194_classical_lr": ood_full_194,
        "rag_degradation_diagnostics": rag_diagnostics,
        "b4_error_taxonomy": {
            "total_errors": len(taxonomy_rows),
            "total_items": len(gold_test),
            "counts_by_root_cause": taxonomy_counts,
        },
        "near_duplicate_train_vs_test": near_dup_audit,
    }
    (out_dir / "offline_scientific_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Render concise Markdown report for report/slides
    md = [
        "# Offline Scientific Audit & Error Isolation (`locked-test-v1`, Read-Only)",
        "",
        "## 1. Macro-F1 + 95% Item-Bootstrap CI (`n=120`, 2,000 resamples)",
        "| Config | Emotion Macro-F1 (95% CI) | Sentiment Macro-F1 (95% CI) | Answerable-100 Emo F1 | Seed s1=s2 |",
        "|---|---:|---:|---:|---:|",
    ]
    for cfg in CONFIGS:
        st = per_config_stats[cfg]
        eb, sb = st["emotion_bootstrap"], st["sentiment_bootstrap"]
        md.append(
            f"| **{cfg}** | {eb['point']:.4f} [{eb['ci95_low']:.4f}, {eb['ci95_high']:.4f}] | "
            f"{sb['point']:.4f} [{sb['ci95_low']:.4f}, {sb['ci95_high']:.4f}] | "
            f"{st['answerable_100_emotion_f1']:.4f} | {st['seed_agreement']['exact_label_match_s1_s2']} |"
        )
    lrb_e = classical_summary["lr_plus_rule_abstain_120"]["emotion_bootstrap"]
    lrb_s = classical_summary["lr_plus_rule_abstain_120"]["sentiment_bootstrap"]
    raw_b = classical_summary["b4_raw_llm_before_verifier_120"]
    md.append(
        f"| **Classical LR + Gate (No LLM)** | {lrb_e['point']:.4f} [{lrb_e['ci95_low']:.4f}, {lrb_e['ci95_high']:.4f}] | "
        f"{lrb_s['point']:.4f} [{lrb_s['ci95_low']:.4f}, {lrb_s['ci95_high']:.4f}] | "
        f"{classical_summary['lr_pure_on_answerable_100_emotion_f1']:.4f} | deterministic |"
    )
    md.append(
        f"| **B4 Raw LLM (Pre-Verifier)** | {raw_b['point']:.4f} [{raw_b['ci95_low']:.4f}, {raw_b['ci95_high']:.4f}] | — | — | — |"
    )

    md += [
        "",
        "## 2. Paired Bootstrap Significance Tests (2,000 resamples)",
        "| Comparison (B - A) | Delta Macro-F1 | 95% CI of Delta | p-value (2-sided) | Significant (p<0.05)? |",
        "|---|---:|---:|---:|:---:|",
    ]
    for name, pt in paired_tests.items():
        md.append(
            f"| `{name}` | {pt['delta_b_minus_a']:+.4f} | [{pt['ci95_low']:+.4f}, {pt['ci95_high']:+.4f}] | "
            f"{pt['p_value_two_sided']:.4f} | {'YES' if pt['significant_at_0_05'] else 'NO'} |"
        )

    md += [
        "",
        "## 3. Per-Class Emotion F1 on Locked Test (`B1`, `B3`, `B4`, `B5`, `B6`, `Classical LR`)",
        "| Label | Support | B1 | B3 | B4 | B5 | B6 | Classical LR+Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lbl in EMO_LABELS:
        sup = per_config_stats["B4"]["emotion_per_class"]["per_class"][lbl]["support"]
        vals = [per_config_stats[c]["emotion_per_class"]["per_class"][lbl]["f1"] for c in ("B1", "B3", "B4", "B5", "B6")]
        lr_v = classical_summary["lr_plus_rule_abstain_120"]["emotion_per_class"]["per_class"][lbl]["f1"]
        md.append(f"| **{lbl}** | {sup} | " + " | ".join(f"{v:.4f}" for v in vals) + f" | {lr_v:.4f} |")

    md += [
        "",
        "## 4. Calibration (Heuristic vs Dev-Fitted Temperature Scaling on Test)",
        "| Config | Raw ECE | Raw Brier | Temp (fit on Dev) | Calibrated ECE | Calibrated Brier |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cfg in ("B4", "B5", "B6"):
        c = calibration[cfg]
        md.append(
            f"| **{cfg}** | {c['raw_heuristic']['ece']:.4f} | {c['raw_heuristic']['brier']:.4f} | "
            f"{c['dev_fitted_temperature']:.2f} | {c['post_temperature_scaling']['ece']:.4f} | "
            f"{c['post_temperature_scaling']['brier']:.4f} |"
        )

    md += [
        "",
        "## 5. Ambiguity-Aware Evaluation (`disagreement_log.json` Human Conflict Slice)",
        "| Config | Strict Macro-F1 | Ambiguity-Aware Macro-F1 | Conflict Slice Strict Acc | Conflict Slice Relaxed Acc |",
        "|---|---:|---:|---:|---:|",
    ]
    for cfg in ("B1", "B3", "B4", "B5", "B6"):
        a = ambiguity_eval[cfg]
        md.append(
            f"| **{cfg}** | {a['strict_macro_f1']:.4f} | {a['ambiguity_aware_macro_f1']:.4f} | "
            f"{a['ambiguous_slice_strict_acc']:.4f} | {a['ambiguous_slice_relaxed_acc']:.4f} |"
        )

    md += [
        "",
        "## 6. Root-Cause Error Isolation (`B4` Errors on Locked Test) & RAG Diagnostics",
        f"- Total `B4` emotion errors: **{len(taxonomy_rows)} / {len(gold_test)}**",
    ]
    for k, v in taxonomy_counts.items():
        md.append(f"  - `{k}`: **{v}** ({(100.0 * v / max(1, len(taxonomy_rows))):.1f}%)")
    md += [
        f"- **B2/B3 Degradation Evidence:** `B2` span contamination = **{rag_diagnostics['B2']['span_contamination_rate']*100:.1f}%**, "
        f"`B3` policy slot crowding = **{rag_diagnostics['B3']['policy_slot_crowding_pct']*100:.1f}%** of top-k slots.",
        f"- **Train-Test Near-Duplicate Check:** exact normalized overlap = **{near_dup_audit['exact_normalized_overlap']}**, "
        f"`e5-small` cosine >= 0.98 = **{near_dup_audit['cosine_ge_0_98']}** / {near_dup_audit['answerable_test_queries']}.",
        f"- **Full OOD (`n={ood_full_194['n_rows']}` rows) Classical LR Reference:** Emotion Macro-F1 = "
        f"**{ood_full_194['classical_lr_emotion_bootstrap']['point']:.4f}** "
        f"(support: `{ood_full_194['emotion_support']}`).",
    ]
    (out_dir / "offline_scientific_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
