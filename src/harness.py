"""
harness.py  (taruh di src/, jalankan dari folder src/)  -- versi sesuai pedoman NLP_IR

Contoh:
    python harness.py --split dev --configs B4 B5 --seeds 1 2 3
    python harness.py --split dev --configs B6 --b6-parent B4 --seeds 1 2 3

Definisi konfigurasi (mengikuti pedoman, bagian 4):
  B0-B4 : memanggil run_b0..run_b4 di baselines.py dengan model dasar (BASE_MODEL).
  B5    : B4 yang generatornya Qwen + adapter LoRA (model Ollama B5_OLLAMA_MODEL),
          retrieval/index/prompt/budget sama dengan B4. TANPA head scikit-learn.
  B6    : run_b6 dengan parent eksplisit (--b6-parent B4 atau B5), dipilih dari hasil dev.
          B6 parent B4 -> model dasar; B6 parent B5 -> model LoRA.

Pengaman:
  - Menolak berjalan kalau model Ollama yang dibutuhkan belum terdaftar.
  - Kalau Ollama gagal menjawab, program BERHENTI (tidak memakai jawaban karangan
    _SynthesizeBaseFallback). Hasil evaluasi tidak boleh bercampur dengan simulasi.
  - Run yang sudah ada dilewati; kalau parent B6 berbeda, program minta diarsipkan dulu.
"""
try:
    import torch  # noqa: F401  (dimuat paling awal supaya tidak bentrok DLL di Windows)
except ImportError:
    pass

import argparse
import hashlib
import json
import os
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import baselines
from baselines import run_b0, run_b1, run_b2, run_b3, run_b4, run_b6
from config import (BASELINES_DEV_SAMPLES, BASE_MODEL, BENCH_DIR, CHUNKING_STRATEGY,
                    CORPUS_DIR, EMBED_MODEL, MAX_CTX_CHARS, OLLAMA_URL, RES_DIR,
                    TEMPERATURE, TOP_K)
# Pastikan eval_baselines.py punya `if __name__ == "__main__": main()` di paling bawah.
from eval_baselines import score_preds, select_stratified
from ir_metrics import load_jsonl
from retrieval import RetrievalEngine, apply_chunking, chunk_fixed, load_corpus

ALL_CONFIGS = ["B0", "B1", "B2", "B3", "B4", "B5", "B6"]
LORA_MODEL = os.getenv("B5_LORA_MODEL") or os.getenv("B5_OLLAMA_MODEL") or "qwen25-prdect-lora"


# ----------------------------------------------------------------- pengaman
class FallbackTerpakai(RuntimeError):
    pass


def _tolak_fallback(*args, **kwargs):
    err = args[3] if len(args) >= 4 else kwargs
    raise FallbackTerpakai(
        "Ollama gagal menjawab, dan kode tim hendak memakai jawaban KARANGAN (fallback). "
        f"Run dihentikan supaya hasil evaluasi tetap asli. Penyebab: {err}"
    )


baselines._SynthesizeBaseFallback = _tolak_fallback


def cek_model_ollama(butuh):
    url = OLLAMA_URL.replace("/api/generate", "/api/tags")
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            tersedia = [m["name"] for m in json.load(r).get("models", [])]
    except Exception as e:
        raise SystemExit(f"Tidak bisa menghubungi Ollama di {url}: {e}")
    kurang = [m for m in butuh if not any(t == m or t == f"{m}:latest" or t.startswith(m + ":") for t in tersedia)]
    if kurang:
        raise SystemExit(f"Model belum terdaftar di Ollama: {kurang}. Terdaftar sekarang: {tersedia}")


def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def sha256_of(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ----------------------------------------------------------------- konfigurasi
def run_b5_lora(text, engine, category, seed):
    """B5 menurut pedoman: parent B4, generator yang sama dipasangi LoRA, budget sama."""
    out = dict(run_b4(text, engine, category=category, model=LORA_MODEL, seed=seed))
    out["config"] = "B5"
    out["parent_config"] = "B4"
    out["prompt_version"] = out.get("prompt_version", "b4_v1")
    out["adapter_id"] = LORA_MODEL
    return out


def build_runners(fixed_eng, best_eng, b6_parent):
    b6_model = LORA_MODEL if b6_parent == "B5" else BASE_MODEL

    def b6(q, s):
        out = dict(run_b6(q["text"], best_eng, category=q.get("category"), model=b6_model,
                          seed=s, parent_cfg="B4"))
        out["parent_config"] = b6_parent
        return out

    return {
        "B0": lambda q, s: run_b0(q["text"], model=BASE_MODEL, seed=s),
        "B1": lambda q, s: run_b1(q["text"], model=BASE_MODEL, seed=s),
        "B2": lambda q, s: run_b2(q["text"], fixed_eng, model=BASE_MODEL, seed=s),
        "B3": lambda q, s: run_b3(q["text"], best_eng, category=q.get("category"), model=BASE_MODEL, seed=s),
        "B4": lambda q, s: run_b4(q["text"], best_eng, category=q.get("category"), model=BASE_MODEL, seed=s),
        "B5": lambda q, s: run_b5_lora(q["text"], best_eng, q.get("category"), s),
        "B6": b6,
    }


def summarize(run_files):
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
    ap.add_argument("--b6-parent", choices=["B4", "B5"], default=None,
                    help="wajib kalau B6 dijalankan; pilih dari hasil dev dengan aturan yang ditetapkan sebelum melihat angka")
    ap.add_argument("--force", action="store_true", help="hitung ulang walau file run sudah ada")
    ap.add_argument("--allow-test", action="store_true", help="wajib untuk --split test (locked test)")
    args = ap.parse_args()

    if args.split == "test" and not args.allow_test:
        raise SystemExit("Test itu terkunci. Pakai --allow-test hanya untuk hasil akhir, bukan buat memilih konfigurasi.")
    if "B6" in args.configs and not args.b6_parent:
        raise SystemExit("B6 butuh --b6-parent B4 atau B5 (parent dipilih dari hasil dev, bukan ditebak).")

    butuh = {BASE_MODEL}
    if "B5" in args.configs or (("B6" in args.configs) and args.b6_parent == "B5"):
        butuh.add(LORA_MODEL)
    cek_model_ollama(sorted(butuh))

    run_dir = RES_DIR / "harness" / args.split
    run_dir.mkdir(parents=True, exist_ok=True)

    raw_docs = load_corpus(CORPUS_DIR / "corpus.jsonl")
    fixed_eng = RetrievalEngine(chunk_fixed(raw_docs))
    best_eng = RetrievalEngine(apply_chunking(raw_docs, CHUNKING_STRATEGY))

    bench_file = "dev_benchmark_120.jsonl" if args.split == "dev" else "gold_test.jsonl"
    bench_path = BENCH_DIR / bench_file
    items = select_stratified(load_jsonl(bench_path), args.limit)
    runners = build_runners(fixed_eng, best_eng, args.b6_parent)
    commit = git_hash()

    for cfg in args.configs:
        for seed in args.seeds:
            run_path = run_dir / f"{cfg}_seed{seed}.json"
            if run_path.exists() and not args.force:
                if cfg == "B6":
                    lama = json.loads(run_path.read_text(encoding="utf-8"))["manifest"].get("parent_config")
                    if lama != args.b6_parent:
                        raise SystemExit(f"{run_path.name} dibuat dengan parent {lama}, sekarang diminta {args.b6_parent}. "
                                         "Arsipkan file B6 lama dulu supaya tidak tercampur.")
                print(cfg, f"seed={seed}", "(sudah ada, dilewati)")
                continue

            t0 = time.time()
            preds = [runners[cfg](q, seed) for q in items]
            metrics = score_preds(items, preds)
            model_dipakai = {"B5": LORA_MODEL, "B6": LORA_MODEL if args.b6_parent == "B5" else BASE_MODEL}.get(cfg, BASE_MODEL)

            record = {
                "manifest": {
                    "config": cfg,
                    "parent_config": {"B5": "B4", "B6": args.b6_parent}.get(cfg),
                    "seed": seed,
                    "split": args.split,
                    "n_items": len(items),
                    "generator_model": model_dipakai,
                    "base_model": BASE_MODEL,
                    "temperature": TEMPERATURE,
                    "top_k": TOP_K,
                    "max_ctx_chars": MAX_CTX_CHARS,
                    "embed_model": EMBED_MODEL,
                    "chunking": CHUNKING_STRATEGY,
                    "benchmark_file": bench_file,
                    "benchmark_sha256": sha256_of(bench_path),
                    "git_commit": commit,
                    "fallback_dipakai": False,
                    "started_utc": datetime.now(timezone.utc).isoformat(),
                    "wall_seconds": round(time.time() - t0, 1),
                },
                "metrics": metrics,
                "outputs": [{"query_id": q["query_id"], **p} for q, p in zip(items, preds)],
            }
            run_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
            print(cfg, f"seed={seed}", metrics)

    summary = {}
    for cfg in ALL_CONFIGS:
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