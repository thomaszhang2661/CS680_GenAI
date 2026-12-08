#!/bin/bash
# LOCAL driver, round 3: rerun the sweeps with a warm-up pass (baseline, ngram5, ngram3), one `sharing` slot at a time.
sub() { while true; do id=$(ssh kk "cd ~/hw3 && sbatch --parsable $*" 2>/dev/null) && [ -n "$id" ] && { echo "$id"; return; }; sleep 90; done; }
for spec in "scripts/job_p4.sbatch" "-J hw3p5_n5 --export=ALL,NSPEC=5 scripts/job_p5.sbatch" "-J hw3p5_n3 --export=ALL,NSPEC=3 scripts/job_p5.sbatch"; do
  id=$(sub $spec); echo "$(date +%H:%M) submitted $id : $spec"
done
echo DRIVER_DONE
