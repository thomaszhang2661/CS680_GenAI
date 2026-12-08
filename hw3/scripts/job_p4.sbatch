#!/bin/bash
#SBATCH --account=cs6180.202710
#SBATCH -p sharing
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:50:00
#SBATCH -J hw3p4
#SBATCH -o logs/%x-%j.out
# Problem 4 again (baseline concurrency sweep) with the full warm-up pass added to p4_sweep.py.
source ~/hw3/scripts/serve_common.sh
serve_with_retry results/serve_p4_base.log || exit 1
python scripts/p4_sweep.py base 1,2,4,8,16 32 512
stop_server
