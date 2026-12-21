# Truncated SVD for RAG Embedding Compression

This repository contains the experiment code (supplementary material) for the
term paper of the course **IF2123 Aljabar Linier dan Geometri** (Linear Algebra
and Geometry), Teknik Informatika, Institut Teknologi Bandung (ITB). The paper
title is *"Reduksi Dimensi Vektor Embedding Menggunakan Truncated SVD dan
Pengaruhnya terhadap Kualitas Retrieval pada Sistem RAG Domain Keuangan"*
("Dimensionality Reduction of Embedding Vectors Using Truncated SVD and Its
Effect on Retrieval Quality in a Financial-Domain RAG System").

- **Author:** Rafi Pradipta Andira Sulistyo
- **Paper:** _link coming soon_

---

## Motivation & research questions

Document embeddings for RAG are expensive to store and search ($n \times d
\times 4$ bytes). This experiment measures how far embedding dimensions can be
reduced with **truncated SVD** before retrieval quality drops, and compares it
with two naive reduction methods. The following questions are answered:

1. What is the smallest $k$ that still keeps Recall@10 and nDCG@10 close to the
   original embeddings?
2. Is truncated SVD better than naive truncation and random projection at the
   same $k$?
3. How does the singular-value energy ratio relate to retrieval quality?

---

## Method

- **Dataset:** FiQA-2018 (BEIR version), `test` split. Documents are
  `title + " " + text`; only queries with qrels in the test split are evaluated.
- **Models:** `minilm` (`sentence-transformers/all-MiniLM-L6-v2`, $d = 384$) and
  `bge-base` (`BAAI/bge-base-en-v1.5`, $d = 768$). Embeddings are L2-normalized
  `float32`; `bge-base` queries use the official retrieval prefix.
- **Reduction methods** (numpy only, no sklearn): with corpus embeddings
  $E \in \mathbb{R}^{n \times d}$ and query $q \in \mathbb{R}^{1 \times d}$:

  | Method | Fit | Documents | Queries |
  |---|---|---|---|
  | `full` | — | $E$ | $q$ |
  | `svd` | $U, S, V^\top = \mathrm{svd}(E)$; $V_k = V^\top_{:k}$ | $E V_k$ | $q V_k$ |
  | `naive` | — | $E_{[:, :k]}$ | $q_{[:k]}$ |
  | `random` | $R \sim \mathcal{N}(0, 1/k)$, fixed seed | $E R$ | $q R$ |

  After projection, all vectors are L2-renormalized (cosine = dot product).
  Extra SVD variants (only for `bge-base`): `svd_centered` (PCA), `svd_sample10`
  (SVD fit on 10% of documents), `svd_droptop` (drop the first singular
  component, use components $2..k{+}1$). SVD is fit once per model and truncated
  for every $k$; `random` uses seeds 42–46 and is reported as mean ± std.
- **Grid:** $k \in \{d, 512, 384, 256, 128, 64, 32, 16\}$ (values $> d$ dropped).
- **Metrics:** Recall@10, nDCG@10, Recall@100; storage
  $\mathrm{storage\_mb} = (n k + d k) \cdot 4 / 10^6$ (reduced) or
  $n d \cdot 4 / 10^6$ (full); latency (ms per query, batched
  `Z @ z_q` + `np.argpartition`, median of 3 repeats); and for `svd`
  $\mathrm{energy\_ratio} = \sum_{i \le k} \sigma_i^2 / \sum \sigma_i^2$ and
  $\mathrm{recon\_rel\_err} = \|E - E_k\|_F / \|E\|_F$ (computed from $\sigma$).

---

## Key results

The run was executed on a Google Colab **Tesla T4** GPU (see
`results/run_info.json`). All numbers below are read directly from the result
files, rounded to 3 decimals.

**Dataset statistics** (`results/dataset_stats.json`):

| Statistic | Value |
|---|---|
| Documents (corpus) | 57,638 |
| Test queries | 648 |
| Avg. relevant docs per query | 2.633 |
| Avg. document length (words) | 132.900 |
| Avg. query length (words) | 10.940 |

**Recall@10 — `minilm` (baseline full = 0.441):**

| $k$ | svd | naive | random |
|---|---|---|---|
| 384 | 0.441 | 0.441 | 0.412 |
| 256 | 0.440 | 0.421 | 0.397 |
| 128 | 0.402 | 0.384 | 0.362 |
| 64 | 0.356 | 0.279 | 0.283 |
| 32 | 0.265 | 0.164 | 0.159 |
| 16 | 0.153 | 0.057 | 0.060 |

**Recall@10 — `bge-base` (baseline full = 0.481):**

| $k$ | svd | naive | random |
|---|---|---|---|
| 768 | 0.481 | 0.481 | 0.453 |
| 512 | 0.480 | 0.472 | 0.442 |
| 384 | 0.477 | 0.464 | 0.427 |
| 256 | 0.460 | 0.430 | 0.408 |
| 128 | 0.429 | 0.346 | 0.334 |
| 64 | 0.360 | 0.241 | 0.219 |
| 32 | 0.240 | 0.113 | 0.094 |
| 16 | 0.144 | 0.032 | 0.031 |

**Knee points** (`results/knee_points.csv`) — smallest $k$ with
Recall@10 ≥ threshold × full Recall@10:

| Model | Method | 0.90 | 0.95 | 0.99 |
|---|---|---|---|---|
| minilm | svd | 128 | 256 | 256 |
| minilm | naive | 256 | 256 | 384 |
| minilm | random | 256 | — | — |
| bge-base | svd | 256 | 256 | 384 |
| bge-base | naive | 384 | 384 | 768 |
| bge-base | random | 512 | — | — |

(— = no $k$ in the grid reaches the threshold.)

**Storage, full vs. truncated SVD at $k = 256$:**

| Model | full (MB) | svd $k{=}256$ (MB) | energy ratio |
|---|---|---|---|
| minilm | 88.532 | 59.415 | 0.969 |
| bge-base | 177.064 | 59.808 | 0.947 |

**Findings** (supported by the numbers above):

- Truncated SVD is consistently the best reducer: at every $k < d$ its Recall@10 is
  above naive truncation and random projection for both models. The gap widens
  as $k$ shrinks (e.g. at $k = 16$, minilm svd 0.153 vs naive 0.057).
- SVD retains retrieval quality far into compression: for `bge-base` at $k = 256$
  Recall@10 drops only 0.460 vs 0.481 (−0.021), while storage falls from
  177.064 MB to 59.808 MB (≈ 66% smaller). The knee point shows ≥ 90% of full
  Recall@10 needs only $k = 128$ (minilm) / $k = 256$ (bge-base).
- `bge-base` degrades more gracefully than `minilm` under SVD at the same
  fractional dimension (at $k = 128$, bge-base 0.429 vs minilm 0.402), but its
  higher $d = 768$ means bigger absolute storage savings.
- Random projection is weaker than SVD and saturates below its targets: it
  reaches 0.90 threshold only at $k = 256$ (minilm) / $k = 512$ (bge-base) and
  never reaches 0.95 or 0.99.

---

## Figures

| Figure | |
|---|---|
| ![Recall@10 vs k](figures/fig_recall_vs_k.png) | Recall@10 vs. $k$ (log₂ x-axis), two panels (minilm, bge-base); full baseline + svd/naive/random (random with std error bars). |
| ![Energy ratio vs relative Recall@10](figures/fig_energy_vs_recall.png) | Energy ratio vs. Recall@10 relative to full (svd, both models). |
| ![Storage vs Recall@10](figures/fig_tradeoff.png) | Storage (MB) vs. Recall@10 (svd, both models). |
| ![Extra bge-base variants](figures/fig_extra_bge.png) | Recall@10 vs. $k$: svd, svd_centered, svd_sample10, svd_droptop (bge-base). |

Remaining figures: `figures/fig_spectrum.png` ($\sigma_i$ vs $i$, log y),
`figures/fig_energy.png` (cumulative energy ratio vs $k$, with 90/95/99% guides),
and `figures/fig_ndcg_vs_k.png` (nDCG@10 vs $k$).

---

## Repository structure

```
svdrag/
├── README.md              # this file
├── requirements.txt
├── config.yaml
├── src/svdrag/
│   ├── data.py            # load FiQA (corpus, queries, test qrels)
│   ├── embed.py           # sentence-transformers, cached to .npy
│   ├── reduce.py          # full / svd / naive / random + extra variants
│   ├── retrieve.py        # brute-force cosine top-k
│   ├── metrics.py         # Recall@k, nDCG@k, storage, latency
│   ├── experiments.py     # experiment grid
│   └── plots.py           # all figures
├── scripts/
│   ├── 01_embed.py
│   ├── 02_svd_spectrum.py
│   ├── 03_eval_main.py
│   ├── 04_eval_extra.py
│   ├── 05_plots.py
│   └── run_all.sh
├── notebooks/colab_runner.ipynb
├── tests/
├── cache/                 # gitignored: dataset & embedding .npy
├── results/               # CSV/JSON results (committed)
└── figures/               # PNG figures (committed)
```

---

## How to run

### Prerequisites

- Python 3.10+ (developed on 3.13).
- For embedding, a GPU (CUDA) or Apple Silicon (MPS) is strongly recommended;
  CPU works but is slow.
- Disk space for the dataset and the embedding cache.

### 1. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the pipeline

```bash
bash scripts/run_all.sh                 # full run; skips stages whose output exists
bash scripts/run_all.sh --force         # rerun every stage, overwriting output
bash scripts/run_all.sh --skip-embed    # skip embedding (reuse cached .npy)
bash scripts/run_all.sh --smoke         # end-to-end smoke test on synthetic data
```

`scripts/run_all.sh` flags:

| Flag | Meaning |
|---|---|
| (none) | Run all stages; stages whose output already exists are skipped. |
| `--smoke` | Run on small synthetic data; output goes to `results_smoke/` and `figures_smoke/` (gitignored), not `results/` and `figures/`. |
| `--force` | Rerun all stages, overwriting existing output. |
| `--skip-embed` | Skip the embedding stage, reuse cached `.npy` files in `cache/`. |

Individual stages can also be run on their own: `01_embed.py`,
`02_svd_spectrum.py`, `03_eval_main.py`, `04_eval_extra.py`, `05_plots.py`.

### Running on Google Colab

Open `notebooks/colab_runner.ipynb` in Colab and run the cells in order. The
notebook will:

1. Clone this repo.
2. Install dependencies from `requirements.txt`.
3. Run `bash scripts/run_all.sh` (or the variant set in the notebook).
4. Zip `results/` and `figures/` into a single file for download.

Make sure the GPU runtime is active (`Runtime` → `Change runtime type` → `T4 GPU`)
so the embedding stage is fast.

### Estimated time per stage (rough estimate)

All numbers below are **rough estimates** and depend heavily on the machine,
connection, and data size; use them only as an order-of-magnitude guide.

| Stage | CPU (rough) | GPU (rough) | Notes |
|---|---|---|---|
| Download FiQA dataset | 1–5 min | same | once only; cached |
| Corpus + query embedding (`01_embed`) | 1–2 h | 5–15 min | most expensive stage; cached to `.npy` |
| SVD spectrum (`02_svd_spectrum`) | 1–5 min | same | numpy, CPU |
| Main evaluation (`03_eval_main`) | 5–20 min | same | brute-force cosine, CPU |
| Extra evaluation (`04_eval_extra`) | 5–20 min | same | `bge-base` variants |
| Plots (`05_plots`) | < 1 min | same | matplotlib |
| **Total (first run)** | **~2–3 h** | **~20–40 min** | — |
| **Total (embeddings cached)** | **~10–40 min** | **~10–40 min** | `--skip-embed` |

Both models (`minilm` $d=384$, `bge-base` $d=768$) are run; `bge-base` is about
2× more expensive than `minilm` in the embedding stage.

### Tests

```bash
pytest
```

Tests run on CPU without internet or GPU, including a toy example whose values
must match to 3 decimals.

---

## Output files

After a successful full run:

```
results/
├── metrics.csv              # one row per (model, method, k, seed)
├── metrics_summary.csv      # random aggregated + std columns
├── spectrum_{model}.csv     # i, sigma, energy, cum_energy
├── knee_points.csv          # smallest k per recall threshold
├── dataset_stats.json       # dataset statistics
└── run_info.json            # library versions, device, GPU, stage durations, query prefix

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

In `--smoke` mode, output is written to `results_smoke/` and `figures_smoke/`.

---

## Troubleshooting

### Out of memory (OOM) during embedding or evaluation

- Lower `batch_size` in `config.yaml`, then rerun (embedding restarts from
  scratch).
- Make sure no other process is using the GPU, and keep `torch` on `float32`
  (this repo's default).
- Evaluation (brute-force cosine) runs on CPU; for a large corpus make sure RAM
  is sufficient, or run with `--skip-embed` once embedding is done.

### `mps` device (Apple Silicon)

- `device: auto` in `config.yaml` picks `cuda` → `mps` → `cpu` automatically.
- If `mps` misbehaves (crash/error on certain ops), force `device: cpu` in
  `config.yaml` and rerun; results stay correct, just slower.

### Dataset download fails

- The repo uses FiQA-2018 from Hugging Face (`BeIR/fiqa` + `BeIR/fiqa-qrels`) or
  the `beir` package.
- If the download fails or is interrupted, retry (partial cache is safe to
  delete), or use a Hugging Face mirror, e.g.:

  ```bash
  export HF_ENDPOINT=https://hf-mirror.com
  ```

- Make sure the connection is not blocked; alternatively download via the `beir`
  package, which provides its own download utility.

### Reproducibility

- `seed` is set in `config.yaml` (default 42); the `random` method uses seeds
  42–46 and its results are aggregated (mean ± std).
- Embeddings are cached to `cache/embeddings/{model_slug}/`; evaluation does not
  require a GPU.
