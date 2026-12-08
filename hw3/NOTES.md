# HW3 plan (vLLM serving Qwen1.5-MoE-A2.7B-Chat on V100, HumanEval)

Due Sunday 2026-12-13. Deliverable: one PDF write-up + code. Cluster: `ssh kk`, course account `cs6180.202710`,
no compute on the Mac or the login node (everything runs in Slurm jobs). Code in `scripts/`, synced to `kk:~/hw3`.

## Setup facts (checked 2026-12-07)
- courses-gpu is full for me (2 ADH GPUs running); gpu-short submit slots are full (kv4 jobs). Use `sharing` partition,
  V100-SXM2 (node c4035), 1 h limit, so every GPU job is kept under ~55 min and is resumable.
- venv, HumanEval harness clone and the model weights go to `/scratch/zhang.jian5/hw3` (job `hw3env`, `short` partition, CPU).
- Harness `exec` line must be un-commented by hand after reading `human_eval/execution.py`; evaluation runs on CPU (`short`).

## Jobs (one unit each)
| Job | Partition | What | Predicted time |
|---|---|---|---|
| hw3env | short (CPU) | venv + pip install + model download | 20-40 min |
| hw3p1 | sharing V100 | Problem 1: 164 problems one at a time, T=0 | 10 min load + 25 min gen |
| hw3p2 (x3) | sharing V100 | Problem 2: T=0.2/0.5/0.8, first 50 problems, n=5 | 10 min load + ~20 min each |
| hw3p34 | sharing V100 | Problem 3 (curl OTPS) + Problem 4 (sweep 1..16) = baseline for Problem 5 | 10 min load + ~20 min |
| hw3p5 | sharing V100 | Problem 5: n-gram speculative decoding, same sweep | 10 min load + ~20 min |
| eval | short (CPU) | HumanEval scoring of the samples | a few min |

Problem 2 T=0 point = the first 50 samples of Problem 1 (same prompt, T=0); stated in the write-up.

## Predictions (written before any run)
- P1 pass@1 at T=0 over 164: 35-50% (the assignment's range); my guess about 40%. If it is near 0, extraction is broken.
- P2: pass@1 roughly flat across temperatures within the +-0.07 error bar, maybe a drop at 0.8; pass@5 rises with temperature
  (more diverse samples); number of distinct completions per problem rises from 1 (T=0) toward 5.
- P3: single-stream OTPS on a V100 about 30-60 tokens/s (bandwidth bound: ~2.7B active parameters x 2 bytes = 5.4 GB per token);
  the first request is much slower than the rest.
- P4: sub-linear scaling in concurrency (well below 16x at 16), still climbing or flattening by 16; with 16 concurrent requests
  the 11.9k-token KV budget is nearly used, and a batch of different tokens touches many different experts, so the weight
  traffic per step grows with batch size.
- P5: n-gram speculation helps at concurrency 1 (code copies prompt text), hurts or is neutral at 16.
