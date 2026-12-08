#!/bin/bash
#SBATCH --account=cs6180.202710
#SBATCH -p sharing
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:58:00
#SBATCH -o logs/%x-%j.out
# Problem 2: one temperature per job (set TEMP with --export), 50 problems x n=5, 16 requests in flight (resumable).
source ~/hw3/scripts/serve_common.sh
serve_with_retry results/serve_p2_T${TEMP}.log || exit 1
python scripts/p2_gen.py ${TEMP} 5 results/p2_T${TEMP}.jsonl 16
stop_server
