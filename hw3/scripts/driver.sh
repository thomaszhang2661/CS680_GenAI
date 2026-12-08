#!/bin/bash
# LOCAL driver (runs on the Mac, only calls ssh/sbatch): submit the remaining HW3 GPU jobs one by one as `sharing`
# submit slots free up (limit 4 per user, shared with other work), chain the CPU eval jobs behind them.
sub() {  # $1.. = sbatch args; retries until accepted, prints the job id
  while true; do
    id=$(ssh kk "cd ~/hw3 && sbatch --parsable $*" 2>/dev/null) && [ -n "$id" ] && { echo "$id"; return; }
    sleep 90
  done
}
echo "$(date +%H:%M) waiting for p1 12496378"
for spec in "-J hw3p2_T0.2 --export=ALL,TEMP=0.2 scripts/job_p2.sbatch" \
            "-J hw3p2_T0.5 --export=ALL,TEMP=0.5 scripts/job_p2.sbatch" \
            "-J hw3p2_T0.8 --export=ALL,TEMP=0.8 scripts/job_p2.sbatch" \
            "scripts/job_p34.sbatch" \
            "scripts/job_p5.sbatch"; do
  id=$(sub $spec); echo "$(date +%H:%M) submitted $id : $spec"
done
echo DRIVER_DONE
