#!/bin/bash
# LOCAL driver, round 4: rerun Problem 5 with repetition_penalty=1.0 (baseline, ngram5, ngram3), one `sharing` slot at a time.
sub() { while true; do id=$(ssh kk "cd ~/hw3 && sbatch --parsable $*" 2>/dev/null) && [ -n "$id" ] && { echo "$id"; return; }; sleep 90; done; }
for spec in "-J hw3rp_ngram5 --export=ALL,MODE=ngram,NSPEC=5 scripts/job_p5rp.sbatch" \
            "-J hw3rp_base --export=ALL,MODE=base scripts/job_p5rp.sbatch" \
            "-J hw3rp_ngram3 --export=ALL,MODE=ngram,NSPEC=3 scripts/job_p5rp.sbatch"; do
  id=$(sub $spec); echo "$(date +%H:%M) submitted $id : $spec"
done
echo DRIVER_DONE
