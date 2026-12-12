"""
cek_beda.py  (taruh di src/, jalankan: python cek_beda.py)   -- versi 2

Membaca results/harness/dev/B4_seed*.json, B5_seed*.json, B6_seed*.json lalu mencetak:
  1. Nama model yang tercatat di tiap konfigurasi
  2. Berapa item yang label emosi AKHIR berbeda (B4 vs B5, B4 vs B6) dan jawaban mentah berbeda
  3. Berapa item yang emosi pada JAWABAN MENTAH Qwen berbeda (sebelum diproses planner/verifier)
  4. Berapa item yang label akhirnya diubah pipeline dari jawaban mentah, per konfigurasi
Tidak butuh torch, tidak memanggil model.
"""
import glob
import json
import re
from pathlib import Path

run_dir = Path(__file__).resolve().parent.parent / "results" / "harness" / "dev"


def muat(cfg, seed):
    p = run_dir / f"{cfg}_seed{seed}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def mentah(o):
    m = re.search(r"\{.*\}", o.get("raw_output") or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def emo_mentah(o):
    p = mentah(o)
    if not isinstance(p, dict):
        return None
    for k in ("emotion", "Emotion"):
        if k in p:
            return str(p[k]).strip().capitalize()
    return None


print("=== 1. Model yang tercatat per konfigurasi ===")
for cfg in ("B4", "B5", "B6"):
    for f in sorted(glob.glob(str(run_dir / f"{cfg}_seed*.json"))):
        rec = json.loads(Path(f).read_text(encoding="utf-8"))
        man = rec.get("manifest", {})
        modelnya = sorted({o.get("model") for o in rec["outputs"]})
        print(f"  {Path(f).name:<16} output.model={modelnya} | generator={man.get('generator_model')} | parent={man.get('parent_config')}")

print("\n=== 2. Label akhir dan teks mentah: B4 vs B5/B6 ===")
for seed in (1, 2, 3):
    b4 = muat("B4", seed)
    if not b4:
        continue
    base = {o["query_id"]: o for o in b4["outputs"]}
    for cfg in ("B5", "B6"):
        x = muat(cfg, seed)
        if not x:
            continue
        beda_akhir = beda_raw_teks = beda_raw_emosi = dibaca = total = 0
        contoh = []
        for o in x["outputs"]:
            b = base.get(o["query_id"])
            if not b:
                continue
            total += 1
            beda_akhir += o["emotion"] != b["emotion"]
            beda_raw_teks += o.get("raw_output") != b.get("raw_output")
            e_b, e_x = emo_mentah(b), emo_mentah(o)
            if e_b is not None and e_x is not None:
                dibaca += 1
                if e_b != e_x:
                    beda_raw_emosi += 1
                    if len(contoh) < 5:
                        contoh.append((o["query_id"], e_b, e_x, b["emotion"], o["emotion"]))
        print(f"  seed {seed} B4 vs {cfg}: label akhir berbeda {beda_akhir}/{total} | teks mentah berbeda {beda_raw_teks}/{total} "
              f"| EMOSI mentah berbeda {beda_raw_emosi}/{dibaca} (yang bisa dibaca)")
        for qid, rb, rx, fb, fx in contoh:
            print(f"      {qid}: mentah B4={rb} / {cfg}={rx}  ->  akhir B4={fb} / {cfg}={fx}")

print("\n=== 3. Label akhir yang diubah pipeline dari jawaban mentah ===")
for cfg in ("B4", "B5", "B6"):
    for seed in (1,):
        x = muat(cfg, seed)
        if not x:
            continue
        diubah = dibaca = 0
        for o in x["outputs"]:
            e = emo_mentah(o)
            if e is None:
                continue
            dibaca += 1
            diubah += e != o["emotion"]
        print(f"  {cfg} seed {seed}: akhir != mentah pada {diubah}/{dibaca} item yang bisa dibaca")

print("\nCara baca:")
print("  - Model B5 harus 'qwen25-prdect-lora' dan B4 'qwen2.5:1.5b'.")
print("  - EMOSI mentah berbeda > 0 tetapi label akhir sama -> planner/verifier menyeragamkan hasil.")
print("  - EMOSI mentah juga sama -> LoRA hanya mengubah gaya jawaban, bukan tebakan emosinya.")