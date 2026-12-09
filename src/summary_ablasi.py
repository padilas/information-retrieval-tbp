"""
ringkas_ablasi.py  (taruh di src/, jalankan: python ringkas_ablasi.py)

Membaca results/ablation_a*.json dan mencetak ringkasan per ablasi.
Juga membandingkan 'selected' (yang tertulis di file) dengan varian yang skor
F1 emosinya paling tinggi, supaya kelihatan kalau pilihan tidak sesuai angka.
Tidak butuh torch, tidak memanggil model.
"""
import json
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "results"


def muat(nama):
    p = RES / f"ablation_{nama}.json"
    if not p.exists():
        print(f"\n[{nama.upper()}] file tidak ada: {p.name}")
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def f(x, nd=3):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x)


def cek_selected(d, grup, kunci="macro_f1_emotion"):
    varian = d.get(grup, {})
    tertulis = d.get("selected")
    skor = {k: (v.get(kunci) if kunci in v else None) for k, v in varian.items()}
    skor = {k: s for k, s in skor.items() if isinstance(s, (int, float))}
    if not skor:
        return
    terbaik = max(skor, key=skor.get)
    seri = sorted(skor.values()).count(skor[terbaik]) > 1
    print(f"  selected (tertulis di file) : {tertulis}")
    print(f"  skor {kunci} tertinggi : {terbaik}" + ("  (SERI dengan varian lain)" if seri else ""))
    if tertulis != terbaik:
        print("  >> PERHATIAN: pilihan di file tidak sama dengan skor tertinggi.")


# ---------------- A1 ----------------
d = muat("a1")
if d:
    print("\n[A1] Chunking (retriever tetap: hybrid_rerank)")
    print(f"  {'varian':<16}{'chunk':>6}{'R@5':>7}{'R@10':>7}{'nDCG@10':>9}{'MRR@10':>8}{'ctx_ground':>11}{'ans_ground':>11}")
    for k, v in d["variants"].items():
        print(f"  {k:<16}{v['index_size_chunks']:>6}{f(v['passage_recall@5']):>7}{f(v['passage_recall@10']):>7}"
              f"{f(v['ndcg@10']):>9}{f(v['mrr@10']):>8}{f(v['context_groundedness']):>11}{f(v['answer_groundedness']):>11}")
    print(f"  selected: {d.get('selected')}")

# ---------------- A2 ----------------
d = muat("a2")
if d:
    print("\n[A2] Metode retrieval")
    print(f"  {'metode':<16}{'R@5':>7}{'R@10':>7}{'nDCG@10':>9}{'MRR@10':>8}")
    for k, v in d["methods"].items():
        print(f"  {k:<16}{f(v['recall@5']):>7}{f(v['recall@10']):>7}{f(v['ndcg@10']):>9}{f(v['mrr@10']):>8}")
    print(f"  selected: {d.get('selected')}")

# ---------------- A3 ----------------
d = muat("a3")
if d:
    print("\n[A3] Verifier (basis B4)")
    print(f"  {'varian':<38}{'F1 emosi':>9}{'F1 sent':>9}{'unsupp':>8}{'false_ref':>10}{'missed':>8}{'p95(s)':>8}")
    for k, v in d["variants"].items():
        print(f"  {k:<38}{f(v['macro_f1_emotion']):>9}{f(v['macro_f1_sentiment']):>9}{f(v['unsupported_claim_rate']):>8}"
              f"{f(v['false_refusal_rate']):>10}{f(v['missed_refusal_rate']):>8}{f(v['p95_latency_ms'] / 1000, 1):>8}")
    cek_selected(d, "variants")

# ---------------- A4 ----------------
d = muat("a4")
if d:
    print("\n[A4] Adapter LoRA / head (basis B4)")
    print(f"  {'varian':<18}{'domain':<20}{'F1 emosi':>9}{'F1 sent':>9}{'evidence':>9}")
    for k, v in d["variants"].items():
        for dom, m in v.items():
            print(f"  {k:<18}{dom:<20}{f(m['macro_f1_emotion']):>9}{f(m['macro_f1_sentiment']):>9}{f(m['evidence_support']):>9}")
    a = d.get("analysis", {})
    print(f"  gain F1 emosi in-domain: {f(a.get('in_domain_f1_emotion_gain'))} | OOD: {f(a.get('ood_f1_emotion_gain'))}")
    print("  CATATAN: angka resource_overhead di file ini berasal dari training_log.json;")
    print("           beberapa nilainya kemungkinan ditulis manual, jangan disebut hasil pengukuran.")
    print(f"  selected (tertulis di file) : {d.get('selected')}")

# ---------------- A5 ----------------
d = muat("a5")
if d:
    print("\n[A5] Tool calling (basis B5, B6)")
    print(f"  {'varian':<20}{'F1 emosi':>9}{'F1 sent':>9}{'tool_ok':>9}{'unsafe':>8}{'overrun':>9}{'p95(s)':>8}")
    for k, v in d["variants"].items():
        print(f"  {k:<20}{f(v['macro_f1_emotion']):>9}{f(v['macro_f1_sentiment']):>9}{f(v['tool_correctness']):>9}"
              f"{f(v['unsafe_call_rate']):>8}{f(v['budget_overrun_rate']):>9}{f(v['p95_latency_ms'] / 1000, 1):>8}")
    s = d.get("security_and_budget_audit", {})
    print(f"  probe keamanan: {s.get('adversarial_probes')} probe, unsafe_call_rate={s.get('unsafe_call_rate')}")
    cek_selected(d, "variants")

# ---------------- A6 ----------------
d = muat("a6")
if d:
    print("\n[A6] Kebijakan retrieval (basis B4)")
    print(f"  {'kebijakan':<28}{'F1 emosi':>9}{'retry':>7}{'token':>7}{'tok/F1':>8}")
    for k, v in d["policies"].items():
        print(f"  {k:<28}{f(v['macro_f1_emotion']):>9}{f(v['avg_retries'], 2):>7}{f(v['avg_tokens'], 0):>7}{f(v['tokens_per_f1_unit'], 0):>8}")
        for sl, m in v.get("slices", {}).items():
            print(f"      slice {sl:<20} n={m['samples']:<3} F1 emosi={f(m['macro_f1_emotion'])}")
    cek_selected(d, "policies")

# ---------------- A7 ----------------
d = muat("a7")
if d:
    print("\n[A7] Anggaran konteks (basis B3)")
    print(f"  {'anggaran':<14}{'top_k':>6}{'max_char':>9}{'macro_F1':>9}{'p95(s)':>8}{'token':>7}")
    for k, v in d["budgets"].items():
        print(f"  {k:<14}{v['top_k']:>6}{v['max_ctx_chars']:>9}{f(v['macro_f1']):>9}{f(v['p95_latency_ms'] / 1000, 1):>8}{f(v['avg_tokens'], 0):>7}")
    print(f"  selected: {d.get('selected')}")

print("\nPengecekan silang dengan tabel harness (seed berbeda, jadi selisih kecil wajar):")
print("  A3 verifier ~ B4 | A4 peft ~ B5 | A5 with_tools ~ B6 | A6 adaptive ~ B4 | F1 emosi sekitar 0.83 untuk soal dev yang sama.")