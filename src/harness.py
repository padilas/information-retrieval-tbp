"""
run_harness.py  (taruh di src/, jalankan dari folder src/)

Contoh:
    python run_harness.py --split dev --limit 20 --seeds 1 2 3
    python run_harness.py --split dev --configs B0 B1 --limit 10

Apa yang dilakukan:
  1. Untuk tiap konfigurasi (B0-B6) dan tiap seed -> jalankan semua item, hitung rapor
     lewat score_preds (punya eval_baselines.py, tidak ditulis ulang).
  2. Simpan 1 file per run (rapor + raw output + manifest) -> bisa dilanjutkan kalau terputus.
  3. Rangkum rata-rata dan simpangan baku antar seed -> tabel B0-B6.
"""
import torch
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone

import numpy as np

from baselines import run_b0, run_b1, run_b2, run_b3, run_b4, run_b5, run_b6
from config import (BASELINES_DEV_SAMPLES, BASE_MODEL, BENCH_DIR,
                    CHUNKING_STRATEGY, CORPUS_DIR, RES_DIR)
# CATATAN: pastikan eval_baselines.py punya `if __name__ == "__main__": main()`
# di paling bawah, kalau tidak, import ini akan langsung menjalankan evaluasi.
from eval_baselines import score_preds, select_stratified
from ir_metrics import load_jsonl
from retrieval import RetrievalEngine, apply_chunking, chunk_fixed, load_corpus

ALL_CONFIGS = ["B0", "B1", "B2", "B3", "B4", "B5", "B6"]


def sha256_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_runners(fixed_eng, best_eng):
    """Sama seperti `runners` di main() eval_baselines, tapi seed jadi variabel (s)."""
    return {
        "B0": lambda q, s: run_b0(q["text"], model=BASE_MODEL, seed=s),
        "B1": lambda q, s: run_b1(q["text"], model=BASE_MODEL, seed=s),
        "B2": lambda q, s: run_b2(q["text"], fixed_eng, model=BASE_MODEL, seed=s),
        "B3": lambda q, s: run_b3(q["text"], best_eng, category=q.get("category"), model=BASE_MODEL, seed=s),
        "B4": lambda q, s: run_b4(q["text"], best_eng, category=q.get("category"), model=BASE_MODEL, seed=s),
        "B5": lambda q, s: run_b5(q["text"], best_eng, category=q.get("category"), model=BASE_MODEL, seed=s),
        "B6": lambda q, s: run_b6(q["text"], best_eng, category=q.get("category"), model=BASE_MODEL, seed=s),
    }


def summarize(run_files):
    """Dari beberapa file run -> mean dan std tiap metrik."""
    reports = [json.loads(p.read_text(encoding="utf-8"))["metrics"] for p in run_files]
    out = {}
    for key in reports[0]:
        if key == "samples":
            out[key] = reports[0][key]
            continue
        vals = np.array([r[key] for r in reports], dtype=float)
        out[key] = {"mean": round(float(vals.mean()), 4),
                    "std": round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 4),
                    "n_runs": len(vals)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--limit", type=int, default=BASELINES_DEV_SAMPLES)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--configs", nargs="+", default=ALL_CONFIGS, choices=ALL_CONFIGS)
    ap.add_argument("--force", action="store_true", help="hitung ulang walau file run sudah ada")
    ap.add_argument("--allow-test", action="store_true", help="wajib untuk --split test (locked test)")
    args = ap.parse_args()

    if args.split == "test" and not args.allow_test:
        raise SystemExit("Test itu terkunci. Pakai --allow-test hanya untuk hasil akhir, bukan buat memilih konfigurasi.")

    run_dir = RES_DIR / "harness" / args.split
    run_dir.mkdir(parents=True, exist_ok=True)

    # --- data & mesin pencari (sama seperti main() eval_baselines) ---
    raw_docs = load_corpus(CORPUS_DIR / "corpus.jsonl")
    fixed_eng = RetrievalEngine(chunk_fixed(raw_docs))
    best_eng = RetrievalEngine(apply_chunking(raw_docs, CHUNKING_STRATEGY))

    bench_file = "dev_benchmark_120.jsonl" if args.split == "dev" else "gold_test.jsonl"
    bench_path = BENCH_DIR / bench_file
    items = select_stratified(load_jsonl(bench_path), args.limit)
    runners = build_runners(fixed_eng, best_eng)

    # --- loop utama: konfigurasi x seed ---
    for cfg in args.configs:
        for seed in args.seeds:
            run_path = run_dir / f"{cfg}_seed{seed}.json"
            if run_path.exists() and not args.force:
                print(cfg, f"seed={seed}", "(sudah ada, dilewati)")
                continue

            t0 = time.time()
            preds = [runners[cfg](q, seed) for q in items]
            metrics = score_preds(items, preds)

            record = {
                "manifest": {   # <- ini "run manifest" yang diminta spec
                    "config": cfg,
                    "seed": seed,
                    "split": args.split,
                    "n_items": len(items),
                    "model": BASE_MODEL,
                    "chunking": CHUNKING_STRATEGY,
                    "benchmark_file": bench_file,
                    "benchmark_sha256": sha256_of(bench_path),
                    "started_utc": datetime.now(timezone.utc).isoformat(),
                    "wall_seconds": round(time.time() - t0, 1),
                },
                "metrics": metrics,
                "outputs": [{"query_id": q["query_id"], **p} for q, p in zip(items, preds)],
            }
            run_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
            print(cfg, f"seed={seed}", metrics)

    # --- ringkasan: mean +- std antar seed ---
    summary = {}
    for cfg in args.configs:
        files = sorted(run_dir.glob(f"{cfg}_seed*.json"))
        if files:
            summary[cfg] = summarize(files)

    out_path = RES_DIR / f"harness_{args.split}_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== RINGKASAN (mean ± std antar seed) ===")
    for cfg, m in summary.items():
        f1s, f1e = m["macro_f1_sentiment"], m["macro_f1_emotion"]
        print(f"{cfg}: F1 sentimen {f1s['mean']:.3f} ± {f1s['std']:.3f} | "
              f"F1 emosi {f1e['mean']:.3f} ± {f1e['std']:.3f} | "
              f"evidence {m['evidence_support']['mean']:.3f} | "
              f"p95 {m['p95_latency_ms']['mean']:.0f} ms | n_runs={f1s['n_runs']}")
    print("Tersimpan di:", out_path)


if __name__ == "__main__":
    main()