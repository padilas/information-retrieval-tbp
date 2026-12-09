"""
cek_frasa_v2.py  (taruh di src/, jalankan: python cek_frasa_v2.py)

Memeriksa:
  A. Semua daftar frasa tetap di advanced_rag.py (frasa di predict_with_lora_head
     dan semua tuple *_markers di tool calibrated_affect_probe dsb.)
     -> muncul di train / dev / test yang mana?
  B. ID soal evaluasi (D_ANS_xxx, D_UNANS_xxx, Q_ANS_xxx, Q_UNANS_xxx) yang tertulis di kode.
Tidak butuh torch, tidak memanggil model. Hanya membaca file.
"""
import json
import re
from pathlib import Path

import pandas as pd

from config import BENCH_DIR, PROC_DIR

SRC = Path(__file__).resolve().parent
kode = (SRC / "advanced_rag.py").read_text(encoding="utf-8")


def literal(teks):
    out = []
    for a, b in re.findall(r'"([^"\n]+)"|\'([^\'\n]+)\'', teks):
        s = (a or b).strip().lower()
        if len(s) >= 3:
            out.append(s)
    return out


# ---------- A. kumpulkan daftar frasa ----------
daftar = {}

head = []
for baris in kode.splitlines():
    m = re.search(r"for m in \((.*)\)\s*:?", baris)
    if m and "in low" in baris:
        head += literal(m.group(1))
daftar["frasa di predict_with_lora_head"] = sorted(set(head))

lines = kode.splitlines()
i = 0
while i < len(lines):
    m = re.match(r"\s*(\w+_markers)\s*=\s*\((.*)$", lines[i])
    if m:
        nama, isi = m.group(1), m.group(2)
        if isi.rstrip().endswith(")"):
            blok = isi.rstrip()[:-1]
        else:
            blok = isi
            i += 1
            while i < len(lines) and lines[i].strip() != ")":
                blok += "\n" + lines[i]
                i += 1
        daftar[nama] = sorted(set(literal(blok)))
    i += 1


def baca_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x)["text"].lower() for x in f if x.strip()]


gold = BENCH_DIR / "gold_test.jsonl"
sumber = {
    "train": "\n".join(str(t).lower() for t in pd.read_csv(PROC_DIR / "train.csv")["Customer Review"]),
    "dev": "\n".join(baca_jsonl(BENCH_DIR / "dev_benchmark_120.jsonl")),
    "test": "\n".join(baca_jsonl(gold if gold.exists() else BENCH_DIR / "benchmark_120.jsonl")),
}

print("=== A. Daftar frasa tetap vs data ===")
print(f"{'daftar':<36}{'jml':>5}{'train':>7}{'dev':>6}{'test':>6}{'hanya dev/test':>16}")
total_eval_only = {}
for nama, fr in daftar.items():
    di = {k: {f for f in fr if f in blob} for k, blob in sumber.items()}
    eval_only = sorted((di["dev"] | di["test"]) - di["train"])
    total_eval_only[nama] = eval_only
    print(f"{nama:<36}{len(fr):>5}{len(di['train']):>7}{len(di['dev']):>6}{len(di['test']):>6}{len(eval_only):>16}")

print("\nContoh frasa yang muncul di dev/test tapi TIDAK di train (maks 6 per daftar):")
for nama, fo in total_eval_only.items():
    if fo:
        print(f"  [{nama}]")
        for f in fo[:6]:
            print(f"    - {f}")

# ---------- B. ID soal evaluasi di kode ----------
print("\n=== B. ID soal evaluasi yang tertulis di kode ===")
pola_id = re.compile(r"\b[DQ]_(?:UN)?ANS_\d+\b")
ditemukan = False
for f in sorted(SRC.glob("*.py")):
    if f.name.startswith("cek_") or f.name in ("harness.py", "run_harness.py", "ringkas.py", "summary.py"):
        continue
    for no, baris in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
        if pola_id.search(baris):
            ditemukan = True
            print(f"  {f.name}:{no}: {baris.strip()[:140]}")
if not ditemukan:
    print("  (tidak ditemukan)")

print("\nCara baca:")
print("  - Frasa 'hanya dev/test' berarti kemungkinan daftar disusun dengan melihat soal evaluasi.")
print("  - ID soal di kode berarti ada logika yang menyebut item evaluasi tertentu.")