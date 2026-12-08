#!/bin/bash
#SBATCH --account=cs6180.202710
#SBATCH -p sharing
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:50:00
#SBATCH -J hw3p34
#SBATCH -o logs/%x-%j.out
# Problems 3 and 4 (and the baseline for problem 5): OTPS with curl, then concurrency sweep 1..16.
source ~/hw3/scripts/serve_common.sh
serve_with_retry results/serve_p34.log || exit 1
grab_kv_lines results/serve_p34.log results/kv_lines_p34.txt
python scripts/p3_otps.py ${P3_TEMP:-0.0} 7 256
python scripts/p4_sweep.py base 1,2,4,8,16 32 512
stop_server
