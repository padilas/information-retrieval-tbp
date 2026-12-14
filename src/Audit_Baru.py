"""
audit_proyek.py  (taruh di src/, jalankan dari folder src/:  python audit_proyek.py)

Satu perintah untuk mengumpulkan semua yang perlu dilihat, dikelompokkan menurut butir pedoman NLP_IR:
  A. Kondisi kode (konflik merge, sintaks, sisa frasa/ID soal, fallback, selected tetap)
  B. Pengaturan aktif (config) dan model Ollama
  C. Butir "Target minimum" pedoman bagian 3 (korpus, benchmark, qrels, anotasi, red-team, repeatability, serving)
  D. Konfigurasi B0-B6 dan ablasi A1-A7 (hasil yang ada)
  E. Bukti LoRA/QLoRA (adapter, training log)
  F. Status Git
Tidak butuh torch, tidak memanggil model. Hasil juga disimpan ke results/audit_proyek.txt (aman dibagikan: tidak mencetak isi .env).
"""
import glob
import json
import re
import statistics
import subprocess
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
OUT = []


def p(s=""):
    print(s)
    OUT.append(str(s))


def judul(t):
    p(f"\n=== {t} ===")


def tanda(ok, teks, gagal="PERLU CEK"):
    p(f"  [{'OK' if ok else gagal}] {teks}")


def aman(nama, fn):
    try:
        fn()
    except Exception as e:  # satu bagian gagal tidak boleh menghentikan audit
        p(f"  [ERROR di bagian '{nama}'] {type(e).__name__}: {str(e)[:150]}")


def baris(path):
    with open(path, encoding="utf-8") as f:
        return sum(1 for x in f if x.strip())


def baca_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


SKIP_DIR = {".git", "__pycache__", "venv", ".venv", "node_modules", "llama.cpp", "merged_tmp"}


def semua_file(pola):
    hasil = []
    for f in ROOT.rglob(pola):
        if not any(part in SKIP_DIR for part in f.parts):
            hasil.append(f)
    return hasil


# ------------------------------------------------------------------ A. kode
def bagian_a():
    judul("A. KONDISI KODE (src/*.py)")
    files = sorted(SRC.glob("*.py"))
    konflik, rusak = [], []
    for f in files:
        txt = f.read_text(encoding="utf-8", errors="replace")
        if re.search(r"^(<<<<<<< |>>>>>>> )|^=======$", txt, re.M):
            konflik.append(f.name)
        try:
            compile(txt, str(f), "exec")
        except SyntaxError as e:
            rusak.append(f"{f.name}:{e.lineno}")
    tanda(not konflik, "tidak ada tanda konflik merge" if not konflik else f"ADA konflik merge di: {konflik}")
    tanda(not rusak, "semua file .py bisa dibaca Python" if not rusak else f"SyntaxError di: {rusak}")

    abaikan = {"sample_annotation.py", "build_corpus.py", "adjudicate.py", "preprocess.py", "audit_proyek.py"}
    pola_id = re.compile(r"\b[DQ]_(?:UN)?ANS_\d+\b")
    temu = []
    for f in files:
        if f.name in abaikan or f.name.startswith(("cek_", "summary", "ringkas")):
            continue
        for i, b in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if pola_id.search(b):
                temu.append(f"{f.name}:{i}")
    tanda(not temu, "tidak ada ID soal evaluasi di kode" if not temu else f"ID soal evaluasi tertulis di kode: {temu[:6]}")

    marker, lexicon = [], []
    for f in files:
        if f.name.startswith(("cek_", "audit")):
            continue
        for i, b in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if re.search(r"\b(?!loyalty)\w+_markers\s*=\s*\(", b):
                marker.append(f"{f.name}:{i}")
            if re.search(r"for m in \(", b) and "in low" in b:
                lexicon.append(f"{f.name}:{i}")
    tanda(not marker and not lexicon, "tidak ada daftar marker/frasa tulisan tangan" if not (marker or lexicon)
          else f"daftar frasa/marker tulisan tangan: {(marker + lexicon)[:6]}")

    bl = SRC / "baselines.py"
    if bl.exists():
        t = bl.read_text(encoding="utf-8", errors="replace")
        ada = "def _SynthesizeBaseFallback" in t
        tanda(not ada, "fungsi jawaban karangan (_SynthesizeBaseFallback) sudah dihapus" if not ada
              else "_SynthesizeBaseFallback MASIH ADA di baselines.py (minta dihapus/diganti error)")
        for f in ("harness.py", "ablation_a1.py", "ablation_a3.py", "ablation_a4.py", "ablation_a5.py", "ablation_a6.py", "ablation_a7.py"):
            fp = SRC / f
            if fp.exists():
                dijaga = "_SynthesizeBaseFallback =" in fp.read_text(encoding="utf-8", errors="replace")
                tanda(dijaga, f"{f}: penjaga fallback terpasang" if dijaga else f"{f}: BELUM ada penjaga fallback")
    hardcode = []
    for f in sorted(SRC.glob("ablation_a*.py")):
        for baris_kode in f.read_text(encoding="utf-8", errors="replace").splitlines():
            # ditandai hanya kalau nilainya string mati di akhir baris (bukan "..." if kondisi else "...")
            if "selected" in baris_kode and re.search(r'"selected"\]?\s*[:=]\s*"[^"]+"\s*,?\s*$', baris_kode):
                hardcode.append(f.name)
                break
    tanda(not hardcode, "`selected` di ablasi dihitung dari hasil" if not hardcode
          else f"`selected` ditulis tetap di: {hardcode}")
    pola_tie = []
    for f in sorted(SRC.glob("ablation_a*.py")):
        t = f.read_text(encoding="utf-8", errors="replace")
        if re.search(r"macro_f1_emotion\"\]\s*>=", t) or re.search(r">=\s*(v_no|p_fix|score_no)", t):
            pola_tie.append(f.name)
    if pola_tie:
        p(f"  [CATATAN] aturan seri memakai '>=' (varian kompleks menang saat seri) di: {pola_tie}")
    pemanggil = 0
    for f in files:
        t = f.read_text(encoding="utf-8", errors="replace")
        pemanggil += len(re.findall(r"call_hf_peft_adapter\(", t)) - len(re.findall(r"def call_hf_peft_adapter\(", t))
    p(f"  [INFO] pemanggilan call_hf_peft_adapter (adapter HF langsung): {pemanggil}")


# ------------------------------------------------------------------ B. config
def bagian_b():
    judul("B. PENGATURAN AKTIF DAN MODEL OLLAMA")
    sys.path.insert(0, str(SRC))
    import config as c
    for n in ("BASE_MODEL", "B5_LORA_MODEL", "EMBED_MODEL", "TEMPERATURE", "SEED", "TOP_K", "MAX_CTX_CHARS",
              "CHUNKING_STRATEGY", "INDEX_VERSION", "LLM_TIMEOUT", "B4_MAX_RETRIES", "B4_SUFFICIENCY_THRESHOLD",
              "B6_MAX_TOOL_CALLS", "B6_TOKEN_BUDGET"):
        p(f"  {n} = {getattr(c, n, '(tidak ada)')}")
    p(f"  B5_LORA_ADAPTER_DIR = {getattr(c, 'B5_LORA_ADAPTER_DIR', '(tidak ada)')}")
    tanda(getattr(c, "B5_LORA_MODEL", None) != getattr(c, "BASE_MODEL", None),
          "B5_LORA_MODEL berbeda dari BASE_MODEL", "B5_LORA_MODEL SAMA dengan BASE_MODEL (B5/A4 jadi model dasar)")
    url = getattr(c, "OLLAMA_URL", "http://localhost:11434/api/generate").replace("/api/generate", "/api/tags")
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            nama = [m["name"] for m in json.load(r).get("models", [])]
        p(f"  Model di Ollama: {nama}")
        for butuh in (c.BASE_MODEL, c.B5_LORA_MODEL):
            ok = any(n == butuh or n.startswith(butuh + ":") for n in nama)
            tanda(ok, f"model '{butuh}' terdaftar di Ollama", f"model '{butuh}' BELUM terdaftar di Ollama")
    except Exception as e:
        p(f"  [PERLU CEK] Ollama tidak bisa dihubungi: {type(e).__name__}")


# ------------------------------------------------------------------ C. pedoman bagian 3
def bagian_c():
    judul("C. TARGET MINIMUM PEDOMAN (bagian 3)")
    corpus = ROOT / "data" / "corpus" / "corpus.jsonl"
    n = baris(corpus) if corpus.exists() else 0
    tanda(n >= 300, f"Corpus utama: {n} dokumen (minimal 300)")
    tanda((ROOT / "data" / "processed" / "source_register.json").exists(), "source register ada")
    man = ROOT / "data" / "processed" / "manifest_splits.json"
    tanda(man.exists() and "sha256" in man.read_text(encoding="utf-8"), "manifest split + SHA-256 ada")

    bench = ROOT / "data" / "benchmark"
    for nama in ("dev_benchmark_120.jsonl", "gold_test.jsonl"):
        fp = bench / nama
        n = baris(fp) if fp.exists() else 0
        tanda(n >= 100, f"Benchmark {nama}: {n} instance (minimal 100)")
    qrels = sorted(bench.glob("qrels*.tsv"))
    if qrels:
        for q in qrels:
            kolom = q.read_text(encoding="utf-8").splitlines()[0]
            p(f"  [INFO] {q.name}: kolom = {kolom.replace(chr(9), ' | ')}  | baris = {baris(q) - 1}")
    else:
        tanda(False, "file qrels tidak ditemukan")

    for nama in ("annotator_1.csv", "annotator_2.csv", "disagreement_log.json", "adjudication_notes.json"):
        tanda((bench / nama).exists(), f"anotasi: {nama} ada")
    adj = bench / "adjudication_notes.json"
    if adj.exists():
        d = baca_json(adj)
        p(f"  [INFO] kappa sentimen={d.get('cohen_kappa_sentiment')} emosi={d.get('cohen_kappa_emotion')} | konflik={d.get('disagreement_count')}")

    rt = [f for f in semua_file("*") if re.search(r"red[_-]?team", f.name, re.I) and f.is_file()]
    if rt:
        for f in rt[:5]:
            p(f"  [INFO] file red-team: {f.relative_to(ROOT)} ({baris(f) if f.suffix in ('.jsonl', '.csv', '.tsv') else '-'} baris)")
        tanda(True, "ada file red-team (cek: 20 kasus = 5+5+5+5, ada kolom baseline & mitigation outcome)")
    else:
        tanda(False, "suite red-team (20 kasus) BELUM ada", "BELUM ADA")

    for split in ("dev", "test"):
        d = ROOT / "results" / "harness" / split
        seeds = {}
        for f in d.glob("B*_seed*.json") if d.exists() else []:
            m = re.match(r"(B\d)_seed(\d+)", f.name)
            if m:
                seeds.setdefault(m.group(1), set()).add(int(m.group(2)))
        lengkap = all(len(seeds.get(f"B{i}", ())) >= 3 for i in range(7))
        tanda(lengkap, f"Repeatability {split}: seed per konfigurasi = { {k: len(v) for k, v in sorted(seeds.items())} }",
              "BELUM LENGKAP" if split == "test" else "PERLU CEK")

    kode = [f for f in semua_file("*.py") if f.name != "audit_proyek.py" and not f.name.startswith("cek_")]
    serving = [f for f in kode if re.search(r"(^|_)(app|api|main|server)\.py$", f.name, re.I)]
    kata = [f for f in kode if re.search(r"^\s*(import streamlit|from streamlit|from fastapi|import fastapi)",
                                         f.read_text(encoding="utf-8", errors="ignore"), re.M)]
    ada = serving or kata
    tanda(bool(ada), "Serving: " + (", ".join(str(f.relative_to(ROOT)) for f in (serving + kata)[:4]) if ada else "UI + API BELUM ada"),
          "BELUM ADA")


# ------------------------------------------------------------------ D. B0-B6 dan ablasi
def bagian_d():
    judul("D. KONFIGURASI B0-B6 (results/harness) DAN ABLASI A1-A7")
    for split in ("dev", "test"):
        d = ROOT / "results" / "harness" / split
        if not d.exists():
            p(f"  [INFO] belum ada hasil harness untuk split {split}")
            continue
        p(f"  -- split {split} --  (cfg: runs | n_item | model | parent | F1 emosi mean±std | raw_output ada?)")
        for i in range(7):
            cfg = f"B{i}"
            recs = [baca_json(f) for f in sorted(d.glob(f"{cfg}_seed*.json"))]
            if not recs:
                p(f"  {cfg}: belum ada")
                continue
            f1 = [r["metrics"]["macro_f1_emotion"] for r in recs]
            sd = statistics.stdev(f1) if len(f1) > 1 else 0.0
            n_item = sorted({r["metrics"].get("samples") for r in recs})
            model = sorted({(r.get("manifest") or {}).get("generator_model") or
                            next(iter({o.get("model") for o in r["outputs"]}), None) for r in recs})
            parent = sorted({str((r.get("manifest") or {}).get("parent_config")) for r in recs})
            raw = all("raw_output" in r["outputs"][0] for r in recs)
            p(f"  {cfg}: {len(recs)} run | n={n_item} | {model} | parent={parent} | {statistics.mean(f1):.3f}±{sd:.3f} | raw={'ya' if raw else 'TIDAK'}")
    res = ROOT / "results"
    for i in range(1, 8):
        f = res / f"ablation_a{i}.json"
        if f.exists():
            d = baca_json(f)
            p(f"  A{i}: ada | selected={d.get('selected')} | diubah {datetime.fromtimestamp(f.stat().st_mtime):%d-%m %H:%M}")
        else:
            p(f"  A{i}: BELUM ada hasil")
    ar = SRC / "baselines.py"
    if ar.exists():
        t = ar.read_text(encoding="utf-8", errors="replace")
        for i in range(7):
            tanda(f"def run_b{i}" in t, f"fungsi run_b{i} ada di baselines.py")


# ------------------------------------------------------------------ E. LoRA
def bagian_e():
    judul("E. BUKTI LoRA/QLoRA (models/)")
    d = ROOT / "models" / "qwen25_15b_prdect_lora"
    if not d.exists():
        p("  [PERLU CEK] folder adapter tidak ditemukan")
        return
    for f in sorted(d.iterdir()):
        p(f"  {f.name:<34} {f.stat().st_size / 1024 / 1024:>9.2f} MB  {datetime.fromtimestamp(f.stat().st_mtime):%d-%m-%Y %H:%M}")
    cfg = d / "adapter_config.json"
    if cfg.exists():
        c = baca_json(cfg)
        tanda("peft_version" in c, f"adapter_config: peft_type={c.get('peft_type')} r={c.get('r')} base={c.get('base_model_name_or_path')}"
              + ("" if "peft_version" in c else "  (tampak ditulis tangan, bukan dari PEFT)"))
    lg = d / "training_log.json"
    if lg.exists():
        t = baca_json(lg)
        asli = "loss_history" in t and "hardware_gpu" in t
        tanda(asli, f"training_log: GPU={t.get('hardware_gpu')} epochs={t.get('epochs')} params_dilatih={t.get('trainable_params')} "
                    f"durasi={t.get('training_duration_sec')}s vram={t.get('peak_vram_mb', t.get('peak_memory_mb'))}MB"
              + ("" if asli else "  (tanpa loss_history: kemungkinan log tulisan tangan)"))


# ------------------------------------------------------------------ F. git
def bagian_f():
    judul("F. STATUS GIT")

    def git(*a):
        return subprocess.check_output(["git", *a], cwd=ROOT, text=True, stderr=subprocess.STDOUT, timeout=20).strip()

    p("  commit terakhir: " + git("log", "-1", "--oneline"))
    st = git("status", "--short", "-uall").splitlines()
    p(f"  perubahan belum dikomit: {len(st)} file")
    for s in st[:25]:
        p("    " + s)
    besar = [s for s in st if re.search(r"\.gguf|merged_tmp|\.safetensors|Modelfile", s)]
    tanda(not besar, "tidak ada file model besar yang akan ikut di-commit" if not besar
          else f"file model besar belum di-ignore: {besar[:4]}")


judul(f"AUDIT PROYEK  ({datetime.now():%d-%m-%Y %H:%M})  | folder: {ROOT}")
for nama, fn in (("kode", bagian_a), ("config", bagian_b), ("pedoman", bagian_c), ("hasil", bagian_d),
                 ("lora", bagian_e), ("git", bagian_f)):
    aman(nama, fn)

(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "audit_proyek.txt").write_text("\n".join(OUT), encoding="utf-8")
p("\nTersimpan di results/audit_proyek.txt")