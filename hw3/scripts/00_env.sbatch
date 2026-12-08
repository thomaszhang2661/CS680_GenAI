#!/bin/bash
#SBATCH --account=cs6180.202710
#SBATCH -p short
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:30:00
#SBATCH -J hw3env
#SBATCH -o logs/%x-%j.out
# CPU-only: build the vllm venv in /scratch, clone the HumanEval harness, pre-download the model weights.
set -e
module load python/3.13.5
mkdir -p /scratch/$USER/hw3 && cd /scratch/$USER/hw3
[ -d vllm ] || python3 -m venv vllm
source vllm/bin/activate
pip install -U pip
pip install vllm==0.11.0 "transformers<5"
[ -d human-eval ] || git clone https://github.com/openai/human-eval
export HF_HOME=/scratch/$USER/hw3/hf
python - <<'PY'
from huggingface_hub import snapshot_download
for m in ["Qwen/Qwen1.5-MoE-A2.7B-Chat"]:
    print("downloading", m, flush=True)
    print(snapshot_download(m), flush=True)
PY
python -c "import vllm, transformers; print('vllm', vllm.__version__, 'transformers', transformers.__version__)"
du -sh /scratch/$USER/hw3/vllm /scratch/$USER/hw3/hf
echo ENV_DONE
