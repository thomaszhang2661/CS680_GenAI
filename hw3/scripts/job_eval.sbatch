#!/bin/bash
#SBATCH --account=cs6180.202710
#SBATCH -p short
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
# CPU only: score the samples with the HumanEval harness (WHICH = p1 | p2, set with --export). Executes model code.
module load python/3.13.5
source /scratch/$USER/hw3/vllm/bin/activate
export HE_DIR=/scratch/$USER/hw3/human-eval
cd ~/hw3
pip install -q fire 2>&1 | tail -1
python scripts/evaluate.py ${WHICH}
