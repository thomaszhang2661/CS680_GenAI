#!/bin/bash
#SBATCH --account=cs6180.202710
#SBATCH -p short
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 03:00:00
#SBATCH -J hw3model
#SBATCH -o logs/%x-%j.out
# CPU-only: clone the HumanEval harness and pre-download the model weights (own tiny venv, parallel to hw3env).
set -e
module load python/3.13.5
mkdir -p /scratch/$USER/hw3 && cd /scratch/$USER/hw3
[ -d human-eval ] || git clone https://github.com/openai/human-eval
[ -d dl ] || python3 -m venv dl
source dl/bin/activate
pip install -q huggingface_hub hf_transfer
export HF_HOME=/scratch/$USER/hw3/hf
python - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download("Qwen/Qwen1.5-MoE-A2.7B-Chat"), flush=True)
PY
du -sh /scratch/$USER/hw3/hf
echo MODEL_DONE
