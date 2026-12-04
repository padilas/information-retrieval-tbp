"""
cek_fallback.py  (taruh di src/, jalankan: python cek_fallback.py)

Tujuan: menangkap ALASAN call_llm pindah ke jawaban karangan (fallback) saat menjalankan B2.
Skrip ini tidak mengubah kode tim, hanya "menyadap" fungsi fallback supaya mencetak alasannya.
"""
import baselines as b
from config import BASE_MODEL, CORPUS_DIR, LLM_TIMEOUT
from retrieval import RetrievalEngine, chunk_fixed, load_corpus

asli = b._SynthesizeBaseFallback


def sadap(prompt, seed, elapsed_ms, err_msg):
    print(f"  >> FALLBACK AKTIF | setelah {elapsed_ms:.0f} ms | alasan: {err_msg}")
    return asli(prompt, seed, elapsed_ms, err_msg)


b._SynthesizeBaseFallback = sadap

print("Model:", BASE_MODEL, "| timeout:", LLM_TIMEOUT, "detik")
eng = RetrievalEngine(chunk_fixed(load_corpus(CORPUS_DIR / "corpus.jsonl")))

contoh = [
    "barangnya jelek banget, kecewa parah",
    "mantap bgt recommended, pengiriman cepat",
    "ya begitulah namanya juga barang",
]
for teks in contoh:
    print("\nTeks:", teks)
    hasil = b.run_b2(teks, eng, model=BASE_MODEL, seed=1)
    print(f"  emosi={hasil['emotion']} | latency={hasil['latency_ms']} ms | token={hasil['tokens']}")