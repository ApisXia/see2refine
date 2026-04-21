#!/bin/bash
# ===== PJM directives =====
#PJM -g gm85
#PJM -L rscgrp=share
#PJM -L gpu=2
#PJM -L elapse=15:00:00
#PJM -N {exp_name}
#PJM -j

echo "[INFO] Current working directory at job start:"
pwd

# ensure we’re back at submit dir (not .dXXXX)
cd /work/gm85/m85000/xia_projs/eHMI_LLM_finetuning

echo "[INFO] Changed working directory at job start:"
pwd

set -euxo pipefail

# --- Hugging Face caches on /work ---
export HF_HOME=${{PWD}}/../../.cache
export TRANSFORMERS_CACHE=${{PWD}}/../../.cache
export WANDB_API_KEY="144158783a7392776a20ce3e27477ac918b367cc"

# --- Anaconda environment ---
# --- normalize working dir to where you ran pjsub ---
if [ -n "${{PJM_O_WORKDIR:-}}" ]; then
  cd "$PJM_O_WORKDIR"
fi

echo "[INFO] PWD at runtime:"; pwd
echo "[INFO] Script path    :" "$(realpath "$0")"

# --- find a valid conda root automatically ---
CANDIDATES=(
  "/data/scratch/gm85/m85000/miniconda3"
  "/work/01/gm85/m85000/miniconda3"
  "/work/02/gm85/m85000/miniconda3"
  "/work/gm85/m85000/miniconda3"
  "${{PWD}}/../../miniconda3"
)

CONDA_ROOT=""
for C in "${{CANDIDATES[@]}}"; do
  if [ -f "$C/bin/activate" ]; then
    CONDA_ROOT="$C"
    break
  fi
done

if [ -z "$CONDA_ROOT" ]; then
  echo "[FATAL] Could not find anaconda3. Checked:" >&2
  printf '  - %s\n' "${{CANDIDATES[@]}}" >&2
  exit 1
fi

echo "[INFO] Using CONDA_ROOT: $CONDA_ROOT"
# activate env
# shellcheck disable=SC1091
source "$CONDA_ROOT/bin/activate" ehmi_fine

# sanity
python -V
which python

# print nvidia info
nvidia-smi

# --- Run your program ---
sh {config_path}/run_dpo_train.sh
sh {config_path}/run_dpo_merge.sh