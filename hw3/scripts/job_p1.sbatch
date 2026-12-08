#!/bin/bash
#SBATCH --account=cs6180.202710
#SBATCH -p sharing
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:58:00
#SBATCH -J hw3p1
#SBATCH -o logs/%x-%j.out
# Problem 1: 164 HumanEval problems, one at a time, temperature 0 (resumable).
source ~/hw3/scripts/serve_common.sh
serve_with_retry results/serve_p1.log || exit 1
grab_kv_lines results/serve_p1.log results/kv_lines.txt
python scripts/p1_gen.py results/p1_samples.jsonl
stop_server
