"""
ringkas.py  (taruh di src/, jalankan: python ringkas.py [dev|test])

Membaca semua file run di results/harness/<split>/ lalu mencetak tabel:
rata-rata ± simpangan baku antar seed, per konfigurasi.
Tidak butuh torch, tidak memanggil model, aman dijalankan kapan saja.
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

split = sys.argv[1] if len(sys.argv) > 1 else "dev"
run_dir = Path(__file__).resolve().parent.parent / "results" / "harness" / split

per_cfg = {}
for f in sorted(glob.glob(str(run_dir / "*_seed*.json"))):
    m = re.match(r"(B\d)_seed(\d+)\.json", Path(f).name)
    if not m:
        continue
    rec = json.loads(Path(f).read_text(encoding="utf-8"))
    per_cfg.setdefault(m.group(1), []).append(rec["metrics"])


def ms(values):
    v = np.array(values, dtype=float)
    sd = v.std(ddof=1) if len(v) > 1 else 0.0
    return f"{v.mean():.3f} ± {sd:.3f}"


print(f"Split: {split} | folder: {run_dir}\n")
print(f"{'Cfg':<4}{'runs':>5}  {'F1 emosi':<15}{'F1 sentimen':<15}{'evidence':<15}{'p95 (detik)':<13}{'token':>7}")
for cfg in sorted(per_cfg):
    ms_list = per_cfg[cfg]
    p95 = np.mean([r["p95_latency_ms"] for r in ms_list]) / 1000
    tok = np.mean([r["avg_tokens"] for r in ms_list])
    print(
        f"{cfg:<4}{len(ms_list):>5}  "
        f"{ms([r['macro_f1_emotion'] for r in ms_list]):<15}"
        f"{ms([r['macro_f1_sentiment'] for r in ms_list]):<15}"
        f"{ms([r['evidence_support'] for r in ms_list]):<15}"
        f"{p95:<13.1f}{tok:>7.0f}"
    )

print("\nCatatan: n soal =", {c: v[0]["samples"] for c, v in per_cfg.items()})