#!/bin/bash
#SBATCH --account=cs6180.202710
#SBATCH -p short
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:15:00
#SBATCH -J hw3assets
#SBATCH -o logs/%x-%j.out
# CPU only: figures and tables for the write-up.
source /scratch/$USER/envs/plot/bin/activate
cd ~/hw3
python scripts/make_assets.py
