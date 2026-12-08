#!/bin/bash
#SBATCH --account=cs6180.202710
#SBATCH -p sharing
#SBATCH --gres=gpu:v100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:50:00
#SBATCH -J hw3p5rp
#SBATCH -o logs/%x-%j.out
# Problem 5, corrected: every request carries repetition_penalty=1.0 (RP1=1), so n-gram speculation is not switched off.
# MODE=base -> plain server; MODE=ngram -> n-gram speculative decoding with NSPEC draft tokens.
source ~/hw3/scripts/serve_common.sh
export RP1=1
if [ "$MODE" = ngram ]; then
  SPEC="{\"method\":\"ngram\",\"num_speculative_tokens\":${NSPEC:-5},\"prompt_lookup_max\":4,\"prompt_lookup_min\":2}"
  LABEL=rp1_ngram${NSPEC:-5}
  serve_with_retry results/serve_$LABEL.log --speculative-config "$SPEC" || exit 1
else
  LABEL=rp1_base
  serve_with_retry results/serve_$LABEL.log || exit 1
fi
python scripts/p4_sweep.py $LABEL 1,2,4,8,16 32 512
stop_server
