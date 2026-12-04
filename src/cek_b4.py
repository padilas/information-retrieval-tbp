"""
cek_b4.py  (taruh di src/, jalankan: python cek_b4.py [B4])

Membaca results/harness/dev/B4_seed*.json (atau konfigurasi lain yang disebut di argumen)
dan mencetak:
  1. Berapa item yang jawaban AKHIR berbeda dari jawaban MENTAH Qwen (raw_output)
  2. Aktivitas verifier / repair / retry
  3. Berapa item yang jawaban mentahnya identik antar seed
Tidak butuh torch dan tidak memanggil model.
"""
import glob
import json
import re
import sys
from pathlib import Path

cfg = sys.argv[1] if len(sys.argv) > 1 else "B4"
run_dir = Path(__file__).resolve().parent.parent / "results" / "harness" / "dev"


def parse_raw(raw):
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


runs = {}
for f in sorted(glob.glob(str(run_dir / f"{cfg}_seed*.json"))):
    runs[Path(f).stem] = json.loads(Path(f).read_text(encoding="utf-8"))["outputs"]

if not runs:
    raise SystemExit(f"Tidak ada file {cfg}_seed*.json di {run_dir}")

for name, outs in runs.items():
    mism, unparsable, contoh = 0, 0, []
    for o in outs:
        p = parse_raw(o.get("raw_output"))
        if p is None:
            unparsable += 1
            continue
        if p.get("emotion") != o["emotion"] or p.get("sentiment") != o["sentiment"]:
            mism += 1
            if len(contoh) < 3:
                contoh.append((o["query_id"], p.get("emotion"), o["emotion"]))
    retry = sum(o.get("retry_count", 0) for o in outs) / len(outs)
    print(f"\n[{name}] item={len(outs)}")
    print(f"  jawaban akhir != jawaban mentah Qwen : {mism}")
    print(f"  raw_output tidak bisa dibaca         : {unparsable}")
    print(f"  verifier_applied                     : {sum(bool(o.get('verifier_applied')) for o in outs)}")
    print(f"  unsupported_claim_detected           : {sum(bool(o.get('unsupported_claim_detected')) for o in outs)}")
    print(f"  false_refusal_repaired               : {sum(bool(o.get('false_refusal_repaired')) for o in outs)}")
    print(f"  abstain                              : {sum(bool(o.get('abstain')) for o in outs)}")
    print(f"  rata-rata retry_count                : {retry:.2f}")
    for qid, mentah, akhir in contoh:
        print(f"  contoh beda: {qid} mentah={mentah} -> akhir={akhir}")

names = list(runs)
if len(names) > 1:
    base = {o["query_id"]: o for o in runs[names[0]]}
    print(f"\nPerbandingan antar seed (acuan: {names[0]})")
    for other in names[1:]:
        same_raw = same_label = total = 0
        for o in runs[other]:
            b = base.get(o["query_id"])
            if not b:
                continue
            total += 1
            same_raw += b.get("raw_output") == o.get("raw_output")
            same_label += (b["emotion"], b["sentiment"]) == (o["emotion"], o["sentiment"])
        print(f"  {other}: raw_output identik {same_raw}/{total} | label identik {same_label}/{total}")