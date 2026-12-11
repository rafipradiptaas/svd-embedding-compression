# Cara Menjalankan Eksperimen

Panduan menjalankan pipeline eksperimen *Truncated SVD untuk Kompresi Embedding
RAG*. Repo ini berisi kode eksperimen (bukan makalah). Semua perintah di bawah
dijalankan dari akar repo.

---

## Prasyarat

- Python 3.10+ (dikembangkan di 3.13).
- Untuk embedding: GPU (CUDA) atau Apple Silicon (MPS) sangat disarankan; CPU
  tetap bisa tetapi lambat.
- Ruang disk untuk *dataset* dan *cache* embedding (lihat struktur output).

---

## Menjalankan secara lokal

### 1. Buat virtual environment dan install dependensi

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Jalankan pipeline

```bash
bash scripts/run_all.sh                 # jalankan penuh, skip tahap yang output-nya sudah ada
bash scripts/run_all.sh --force         # jalankan ulang semua tahap
bash scripts/run_all.sh --skip-embed    # lewati tahap embedding (pakai cache .npy yang ada)
bash scripts/run_all.sh --smoke         # smoke test end-to-end dengan data sintetis
```

Flag `scripts/run_all.sh`:

| Flag | Keterangan |
|---|---|
| (tanpa flag) | Jalankan semua tahap; tahap yang output-nya sudah ada dilewati. |
| `--smoke` | Jalankan dengan data sintetis kecil; output ditulis ke `results_smoke/` dan `figures_smoke/` (gitignored), bukan `results/` dan `figures/`. |
| `--force` | Jalankan ulang semua tahap, timpa output yang sudah ada. |
| `--skip-embed` | Lewati tahap embedding, pakai cache `.npy` yang sudah ada di `cache/`. |

Tahapan individu juga bisa dijalankan sendiri: `01_embed.py`, `02_svd_spectrum.py`,
`03_eval_main.py`, `04_eval_extra.py`, `05_plots.py`.

---

## Menjalankan di Google Colab

Buka `notebooks/colab_runner.ipynb` di Colab, lalu jalankan sel-selnya secara
berurutan. Notebook ini akan:

1. Clone repo ini.
2. Install dependensi dari `requirements.txt`.
3. Menjalankan `bash scripts/run_all.sh` (atau varian yang ditentukan di notebook).
4. Men-zip `results/` dan `figures/` menjadi satu berkas untuk diunduh.

Pastikan runtime GPU aktif (`Runtime` → `Change runtime type` → `T4 GPU`) agar
tahap embedding cepat.

---

## Estimasi waktu tiap tahap (perkiraan)

Semua angka di bawah adalah **perkiraan kasar** dan sangat bergantung pada
mesin, koneksi, dan ukuran data. Gunakan hanya sebagai patokan urutan besarnya.

| Tahap | CPU (perkiraan) | GPU (perkiraan) | Catatan |
|---|---|---|---|
| Unduh dataset FiQA | 1–5 menit | sama | hanya sekali; di-cache |
| Embedding korpus + query (`01_embed`) | 1–2 jam | 5–15 menit | tahap termahal; di-cache ke `.npy` |
| Spektrum SVD (`02_svd_spectrum`) | 1–5 menit | sama | numpy, di CPU |
| Evaluasi utama (`03_eval_main`) | 5–20 menit | sama | brute-force cosine, di CPU |
| Evaluasi tambahan (`04_eval_extra`) | 5–20 menit | sama | varian `bge-base` |
| Plot (`05_plots`) | < 1 menit | sama | matplotlib |
| **Total (pertama kali)** | **~2–3 jam** | **~20–40 menit** | — |
| **Total (embedding sudah di-cache)** | **~10–40 menit** | **~10–40 menit** | `--skip-embed` |

Dua model (`minilm` d=384, `bge-base` d=768) dijalankan; `bge-base` sekitar 2×
lebih mahal daripada `minilm` pada tahap embedding.

---

## Struktur output

Setelah run penuh berhasil:

```
results/
├── metrics.csv              # satu baris per (model, method, k, seed)
├── metrics_summary.csv      # random diagregasi + kolom std
├── spectrum_{model}.csv     # i, sigma, energy, cum_energy
├── knee_points.csv          # k terkecil per threshold recall
├── dataset_stats.json       # statistik dataset
└── run_info.json            # versi lib, device, GPU, durasi tahap, prefix query

figures/
├── fig_spectrum.png
├── fig_energy.png
├── fig_recall_vs_k.png
├── fig_ndcg_vs_k.png
├── fig_energy_vs_recall.png
├── fig_tradeoff.png
└── fig_extra_bge.png

cache/                       # gitignored: dataset & embedding .npy
```

Pada mode `--smoke`, output ditulis ke `results_smoke/` dan `figures_smoke/`.

---

## Troubleshooting

### Out of memory (OOM) saat embedding atau evaluasi

- Turunkan `batch_size` di `config.yaml`, lalu jalankan ulang (embedding akan
  dijalankan ulang dari awal).
- Pastikan tidak ada proses lain yang memakai GPU, dan matikan `torch` dengan
  `float32` (default repo ini sudah `float32`).
- Evaluasi (brute-force cosine) dihitung di CPU; untuk korpus besar, pastikan
  RAM cukup atau jalankan dengan `--skip-embed` setelah embedding selesai.

### Perangkat `mps` (Apple Silicon)

- `device: auto` di `config.yaml` memilih `cuda` → `mps` → `cpu` secara otomatis.
- Kalau `mps` bermasalah (crash/error pada operator tertentu), paksa `device: cpu`
  di `config.yaml` lalu jalankan ulang; hasil tetap benar, hanya lebih lambat.

### Download dataset gagal

- Repo memakai FiQA-2018 dari Hugging Face (`BeIR/fiqa` + `BeIR/fiqa-qrels`) atau
  paket `beir`.
- Kalau unduhan gagal/terputus, coba lagi (cache parsial aman dihapus), atau
  pakai mirror Hugging Face, misalnya set variabel:

  ```bash
  export HF_ENDPOINT=https://hf-mirror.com
  ```

- Pastikan koneksi tidak diblokir; alternatifnya unduh lewat paket `beir` yang
  menyediakan util unduhan sendiri.

### Reproduksibilitas

- `seed` diatur di `config.yaml` (default 42); metode `random` memakai seed
  42–46 dan hasilnya diagregasi (mean ± std).
- Embedding di-cache ke `cache/embeddings/{model_slug}/`; hasil evaluasi tidak
  membutuhkan GPU.
