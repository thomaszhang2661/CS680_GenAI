#!/bin/bash
#SBATCH --account=cs6180.202710
#SBATCH -p sharing
#SBATCH --gres=gpu:v100-sxm2:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:50:00
#SBATCH -o logs/%x-%j.out
# Problem 5: n-gram speculative decoding (no extra weights), same prompts / max_tokens / concurrency as the baseline.
# NSPEC sets the number of speculative tokens (--export).
source ~/hw3/scripts/serve_common.sh
SPEC="{\"method\":\"ngram\",\"num_speculative_tokens\":${NSPEC:-5},\"prompt_lookup_max\":4,\"prompt_lookup_min\":2}"
serve_with_retry results/serve_p5_ngram${NSPEC:-5}.log --speculative-config "$SPEC" || exit 1
grab_kv_lines results/serve_p5_ngram${NSPEC:-5}.log results/kv_lines_p5_ngram${NSPEC:-5}.txt
python scripts/p4_sweep.py ngram${NSPEC:-5} 1,2,4,8,16 32 512
grep -iE "spec" results/serve_p5_ngram${NSPEC:-5}.log | tail -40 > results/specdecode_lines_ngram${NSPEC:-5}.txt
stop_server
