#!/usr/bin/env bash
# End-to-end experiment runner for svdrag.
# Usage: bash scripts/run_all.sh [--smoke] [--force] [--skip-embed] [--config PATH]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

SMOKE=0
FORCE=0
SKIP_EMBED=0
CONFIG_PATH="${REPO_ROOT}/config.yaml"

usage() {
  cat <<'EOF'
Usage: bash scripts/run_all.sh [OPTIONS]

Options:
  --smoke           Run with synthetic data (d=384 & 768) -> results_smoke/, figures_smoke/
  --force           Recompute all stages even when outputs already exist
  --skip-embed      Skip Stage 1 (01_embed.py)
  --config PATH     Path to config.yaml (default: ./config.yaml)
  -h, --help        Show this help message
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --smoke)
      SMOKE=1
      shift
      ;;
    --force)
      FORCE=1
      shift
      ;;
    --skip-embed)
      SKIP_EMBED=1
      shift
      ;;
    --config)
      if [ "$#" -lt 2 ]; then
        echo "Error: --config requires a file path" >&2
        exit 1
      fi
      CONFIG_PATH="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

# Select Python interpreter (prefer local .venv if present)
if [ -x "${REPO_ROOT}/.venv/bin/python" ]; then
  PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python)"
else
  echo "Error: Python interpreter not found." >&2
  exit 1
fi

export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

# Resolve directories from config.yaml (fallback to defaults if PyYAML unavailable)
if [ "${SMOKE}" -eq 1 ]; then
  DEFAULT_CACHE="cache/smoke"
  DEFAULT_RESULTS="results_smoke"
  DEFAULT_FIGURES="figures_smoke"
else
  DEFAULT_CACHE="cache"
  DEFAULT_RESULTS="results"
  DEFAULT_FIGURES="figures"
fi

CACHE_DIR="${DEFAULT_CACHE}"
RESULTS_DIR="${DEFAULT_RESULTS}"
FIGURES_DIR="${DEFAULT_FIGURES}"

if RESOLVED_LINES="$("${PYTHON_BIN}" - "${CONFIG_PATH}" "${SMOKE}" 2>/dev/null <<'PY'
import sys
from pathlib import Path
import yaml

cfg_path = Path(sys.argv[1])
smoke = sys.argv[2] == "1"
with cfg_path.open("r", encoding="utf-8") as fh:
    cfg = yaml.safe_load(fh) or {}
sec = cfg.get("smoke", {}) if smoke else cfg.get("paths", {})
print(sec.get("cache_dir", "cache/smoke" if smoke else "cache"))
print(sec.get("results_dir", "results_smoke" if smoke else "results"))
print(sec.get("figures_dir", "figures_smoke" if smoke else "figures"))
PY
)"; then
  CACHE_DIR="$(printf '%s\n' "${RESOLVED_LINES}" | sed -n '1p')"
  RESULTS_DIR="$(printf '%s\n' "${RESOLVED_LINES}" | sed -n '2p')"
  FIGURES_DIR="$(printf '%s\n' "${RESOLVED_LINES}" | sed -n '3p')"
fi

COMMON_ARGS=("--config" "${CONFIG_PATH}")
if [ "${SMOKE}" -eq 1 ]; then
  COMMON_ARGS+=("--smoke")
fi
if [ "${FORCE}" -eq 1 ]; then
  COMMON_ARGS+=("--force")
fi

has_cached_embeddings() {
  local model="$1"
  if [ -f "${CACHE_DIR}/embeddings/${model}/corpus.npy" ] && [ -f "${CACHE_DIR}/embeddings/${model}/queries.npy" ]; then
    return 0
  fi
  if [ -f "${CACHE_DIR}/${model}/corpus.npy" ] && [ -f "${CACHE_DIR}/${model}/queries.npy" ]; then
    return 0
  fi
  return 1
}

metrics_has_scope() {
  local scope="$1"
  local metrics_file="${RESULTS_DIR}/metrics.csv"
  local summary_file="${RESULTS_DIR}/metrics_summary.csv"
  local knee_file="${RESULTS_DIR}/knee_points.csv"
  if [ ! -f "${metrics_file}" ] || [ ! -f "${summary_file}" ] || [ ! -f "${knee_file}" ]; then
    return 1
  fi
  "${PYTHON_BIN}" - "${metrics_file}" "${scope}" <<'PY'
import csv
import sys

metrics_path, scope = sys.argv[1], sys.argv[2]
present = set()
with open(metrics_path, "r", encoding="utf-8", newline="") as fh:
    for row in csv.DictReader(fh):
        present.add((row.get("model", ""), row.get("method", "")))

if scope == "main":
    required = [
        (m, meth)
        for m in ("minilm", "bge-base")
        for meth in ("full", "svd", "naive", "random")
    ]
elif scope == "extra":
    required = [
        ("bge-base", meth)
        for meth in ("svd_centered", "svd_sample10", "svd_droptop")
    ]
else:
    sys.exit(1)

sys.exit(0 if all(pair in present for pair in required) else 1)
PY
}

all_figures_exist() {
  local fig
  for fig in \
    fig_spectrum.png \
    fig_energy.png \
    fig_recall_vs_k.png \
    fig_ndcg_vs_k.png \
    fig_energy_vs_recall.png \
    fig_tradeoff.png \
    fig_extra_bge.png
  do
    if [ ! -f "${FIGURES_DIR}/${fig}" ]; then
      return 1
    fi
  done
  return 0
}

START_TS="$(date +%s)"
echo "============================================================"
echo "svdrag pipeline | mode=$([ "${SMOKE}" -eq 1 ] && echo smoke || echo full) | force=${FORCE} | skip_embed=${SKIP_EMBED}"
echo "  python  : ${PYTHON_BIN}"
echo "  config  : ${CONFIG_PATH}"
echo "  cache   : ${CACHE_DIR}"
echo "  results : ${RESULTS_DIR}"
echo "  figures : ${FIGURES_DIR}"
echo "============================================================"

# Stage 1: Embedding / synthetic data cache
if [ "${SKIP_EMBED}" -eq 1 ]; then
  echo "[SKIP] 01_embed.py (--skip-embed)"
elif [ "${FORCE}" -eq 0 ] \
  && [ -f "${RESULTS_DIR}/dataset_stats.json" ] \
  && has_cached_embeddings "minilm" \
  && has_cached_embeddings "bge-base"; then
  echo "[SKIP] 01_embed.py (cached embeddings and dataset_stats.json already exist)"
else
  echo "[RUN ] 01_embed.py"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/01_embed.py" "${COMMON_ARGS[@]}"
fi

# Stage 2: SVD singular value spectrum
if [ "${FORCE}" -eq 0 ] \
  && [ -f "${RESULTS_DIR}/spectrum_minilm.csv" ] \
  && [ -f "${RESULTS_DIR}/spectrum_bge-base.csv" ]; then
  echo "[SKIP] 02_svd_spectrum.py (spectrum CSVs already exist)"
else
  echo "[RUN ] 02_svd_spectrum.py"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/02_svd_spectrum.py" "${COMMON_ARGS[@]}"
fi

# Stage 3: Main evaluation grid
if [ "${FORCE}" -eq 0 ] && metrics_has_scope "main"; then
  echo "[SKIP] 03_eval_main.py (main evaluation outputs already exist)"
else
  echo "[RUN ] 03_eval_main.py"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/03_eval_main.py" "${COMMON_ARGS[@]}"
fi

# Stage 4: Extra SVD variants (bge-base)
if [ "${FORCE}" -eq 0 ] && metrics_has_scope "extra"; then
  echo "[SKIP] 04_eval_extra.py (extra evaluation outputs already exist)"
else
  echo "[RUN ] 04_eval_extra.py"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/04_eval_extra.py" "${COMMON_ARGS[@]}"
fi

# Stage 5: Figures
if [ "${FORCE}" -eq 0 ] && all_figures_exist; then
  echo "[SKIP] 05_plots.py (all 7 figures already exist)"
else
  echo "[RUN ] 05_plots.py"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/05_plots.py" "${COMMON_ARGS[@]}"
fi

END_TS="$(date +%s)"
ELAPSED="$((END_TS - START_TS))"
echo "============================================================"
echo "svdrag pipeline finished in ${ELAPSED}s"
echo "  results : ${RESULTS_DIR}"
echo "  figures : ${FIGURES_DIR}"
echo "============================================================"
