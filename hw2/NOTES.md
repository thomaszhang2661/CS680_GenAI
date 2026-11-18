# HW2 (MoE) notes

Starter code: `kk:/courses/CS6180.202710/shared/moe_homework` (local copy for reading: `starter/`).

## Facts from the blog (cerebras.ai/blog/moe-guide-debug, read 2026-11-08)
- Bug: top-1 + renormalizing over the selected experts → gate = p/p = 1 → zero CE gradient to the router. Only the LB loss (weight 0.01) trains it.
- Fix: a "null expert" with bias b (blog: b=10, "minimum tuning").
- Blog setup: ~124M GPT-2 (12 layers), modded-nanogpt, Muon, 2.4B tokens. Buggy top-1 is ~1% better than dense; with the null expert, ~2% better.
- Discussion: with Adam the buggy model does NOT beat dense; with Muon it does (unexplained).
- Hash routing never beat dense, except in a 4-layer model.

## Facts from the starter code (train_gpt_moe.py)
- **Gate (L212-216):** `p = softmax(z)`, `g = p_topk / (sum p_topk + b)`. For top-1, g = p/(p+b), where b is in *probability* units, not logit units. My earlier σ(z−b) guess was wrong: with b=10, g ∈ [0.024, 0.091] (p ≥ 1/E = 0.25), not ≈e⁻⁹.
- The router is `nn.Linear(..., bias=False)` and the softmax is shift-invariant, so there is no b ↔ router-bias redundancy.
- **Optimizer:** Muon for all block parameters (router + experts + attention); AdamW for the embedding and lm_head. **fp32, no autocast** → no tensor cores on V100. `use_compile=False`.
- **Dispatch (L185-202):** a Python loop over experts, each iteration with `torch.nonzero` (a host sync) plus gather and `index_add_`. That is E syncs per layer per micro-batch → wall-clock grows with E largely because of the implementation.
- **Timing:** the clock stops for validation and for the router-grad probe. That probe runs every `val_loss_every`=125 steps, does two extra fwd/bwd on one micro-batch, and is excluded from train_time, so it does not pollute step_avg.
- Logged already: CE and LB router grad norms per layer, utilization per layer/expert, router entropy, step_avg. `plot_runs.py` plots them all.
- Tokens per step are fixed (32×1024) regardless of `device_batch_size`; k=4,8 need `--device_batch_size 16`. `seed` only affects init; data order is fixed.
- **Checkpoints are off by default** (`save_every=-1`, ~1.6GB each incl. optimizer state). Any checkpoint-based analysis needs `--save_every 0` **at submission time**.

## Analysis of the gate (for 2a/2c)
- k=1, b=0: g ≡ 1 → ∂L_CE/∂z = 0 exactly.
- b>0: ∂g/∂p = b/(p+b)²; relative sensitivity ∂log g/∂p = 1/p − 1/(p+b) → 0 as b→0 and → 1/p as b→∞.
- Large b ≈ g = p/b, i.e. **Switch Transformer top-1 gating (gate = p, no renorm) times an output scale 1/b**. Prior art: Switch (Fedus et al. 2021) avoids the renorm for exactly this reason. The bug is renormalizing top-k when k=1.
- **Confound:** b also scales every MoE output by ≈p/(p+b). Under Muon (fixed-size updates), that shrinks the experts' effective step on the residual stream by roughly the same factor. So a b-sweep mixes "router gets CE signal" with "MLP output scale / effective LR". This can explain why the best b differs from the blog's.
- b sweep in probability units: 0, 0.1, 1, 10 (+100 if a slot is free; if b=100 is worse than b=10, that points to the scale effect).

## Hypotheses (falsifiable; check in 2c)
- H1 (4 layers, cf. hash routing): the val-loss gap between b=0 and the best b is clearly smaller than the blog's ~1%.
- H2 (scale confound): a control with the same output scale but no router gradient recovers part of the b gain.

## Noise
- Single seed per config. Estimate a noise floor from the std of val loss over the last several eval points (or from the residual around a smooth fit). Don't call 0.2% gaps between adjacent b values without it.

## Wall-clock analysis (Q3c, Q4d)
- Use step_avg from the logs (it excludes val/probe). Same tokens/step everywhere, but device_batch_size 16 for k≥4 doubles the micro-batches → more Python-loop overhead; report it.
- Microbenchmark (one short Slurm job): one MoE layer fwd+bwd per (E,k), CUDA events + synchronize, warmup iterations. Split into router / nonzero+gather / expert GEMMs / index_add, and compare with the dense MLP and the FLOP count. Optionally compare against a batched version (sort by expert + `torch.bmm`, or padded capacity) to separate the intrinsic cost from the implementation.

## Extension candidates (ranked by value/cost)
1. **Scale control (1 run):** `g = (p/(p+b)).detach()`-style, i.e. same output scale as the best b but zero CE gradient to the router. b=0 vs control = scale effect; control vs best b = router-gradient effect. This answers H2 directly.
2. **Causal routing test (0 runs, needs final checkpoints):** at eval, replace the router's choice with a balanced random assignment (keep the gate magnitude) and measure Δval-loss for b=0 vs best b. Token-type specialization alone can't tell "router learned" from "experts adapted to an arbitrary balanced hash" (the LB-loss gradient is input-dependent, so the b=0 router is still x-dependent).
3. **Specialization (0 runs, same checkpoints):** normalized MI between token id and expert per layer, as one comparable number. Mixtral: routing is mostly syntactic/token-level, with little domain specialization. OLMoE reports stronger domain specialization than Mixtral (verify in the papers before citing).
4. Learnable b (1 run): ≥0 constraint; the scale is redundant with c_proj, so the absolute value may be meaningless.
5. Muon vs Adam (≥2 runs: Adam on the block params for b=0 and dense): the most research-like option and the most expensive.

## Schedule (2 concurrent GPU jobs, ~5h each)
- Every run is submitted with `--save_every 0` (final checkpoint only, ~13GB total).
- **Pin the GPU type:** courses-gpu has 2 V100 nodes (4 GPUs each) and 8 P100 nodes. `run.sh` asks for a generic `gpu:1`, so a run could land on a P100, which ruins the wall-clock comparison (and P100 has 16GB). Always submit with `sbatch --gres=gpu:v100-sxm2:1 ...`; a command-line flag overrides the `#SBATCH` line. Check `nvidia-smi` in each run's .txt log.
- Working dir: `kk:~/moe_homework`.
- R1: e4k1 b=0, dense. R2: b=1, b=10. R3: b=0.1, e8k2. R4: e16k4, e32k8 (bs16). R5 (optional): scale control, b=100.
- Q4 runs are all b=0 and don't depend on 2(b) → interleave freely.

## Submission log (2026-11-18, autopilot)
- Done earlier: `logs/dense` (val 3.8655, 1356 ms/step), `logs/e4k1_b0` (val 3.8535, 1517 ms/step), both V100.
- gpu-short (2h limit, H200 only is fast enough) never started a job in ~1 day and the user's other project filled its 8-submit QOS limit, so everything is on courses-gpu V100 (consistent hardware for the wall-clock comparison).
- Two dependency chains (`afterany`), so at most 2 hw2 jobs run at once:
  - Y: e4k1_b1 (11967293) -> e4k1_b0.1 (11967294) -> e16k4 (11967296, 16h)
  - X: e4k1_b10 (11967289) -> e8k2 (11967297) -> e32k8 (11967298, 24h)
- expert_hidden = 12288/E (384/768/1536 for E=32/16/8) so total and active params match; k>=2 runs use b=0 and --device_batch_size 16; all use --save_every 0.
- Not submitted (optional): scale control, b=100. If a run fails, `afterany` still starts the next one; check `sacct` for State.
- 2026-11-18 03:05: courses-gpu test-only said start ~23:08 (20h wait); the `short` partition has a V100-SXM2 node (d1027, 2-day limit) with test-only start ~04:16. Moved both chains to `-p short` (same GPU type): Y: 11967306 -> 11967307 (b0.1) -> 11967308 (e16k4); X: 11967309 (b10) -> 11967310 (e8k2) -> 11967311 (e32k8).
- 2026-11-18 04:24 autopilot: b1 and b10 running (step 2750/10000, ~1524 ms/step, d1027); b0.1, e8k2, e16k4, e32k8 pending; no failures, no duplicates, nothing completed.
- 2026-11-18 04:54 autopilot: 5 running (b1, b10, e16k4 on short d1027; b0.1, e8k2 on courses-gpu, dedup guard worked: their short copies were cancelled); e32k8 pending (est. start 13:24). Step times: ~1524 ms (E=4), ~1577 (e8k2), ~1653 (e16k4). Nothing completed yet.
- 2026-11-18 05:24 autopilot: 5 running, none done: b1 5000/10000, b10 5000, b0.1 2125, e8k2 1250, e16k4 1875; e32k8 pending (est. start 10:07). No failures or duplicates.
- 2026-11-18 05:54 autopilot: 5 running, none done: b1 6000/10000, b10 6000, b0.1 3125, e8k2 2375, e16k4 2875; e32k8 pending (est. start 10:07). No failures or duplicates.
- 2026-11-18 06:24 autopilot: 5 running, none done: b1 7125/10000, b10 7125, b0.1 4250, e8k2 3375, e16k4 3875; e32k8 pending (est. start 10:44). No failures or duplicates.
- 2026-11-18 06:54 autopilot: 5 running, none done: b1 8250/10000, b10 8250, b0.1 5375, e8k2 4500, e16k4 4875; e32k8 pending (est. start 11:18). No failures or duplicates.
- 2026-11-18 07:24 autopilot: 5 running (b1 9375/10000, b10 9250, b0.1 6500, e8k2 5500, e16k4 5875); added a guarded courses-gpu copy of e32k8 (short copy est. start 09:38). No failures or duplicates.
- 2026-11-18 07:42 autopilot: b1 DONE (val 3.9927, 1523.4 ms/step), b10 DONE (val 3.8469, 1523.2 ms/step); filled in report. Running: b0.1, e8k2, e16k4, e32k8 (short copy started 07:38; cancelled its courses-gpu copy). Report docx/pdf regenerated.
- 2026-11-18 07:52 autopilot: running: b0.1 7625/10000, e8k2 6625, e16k4 6875, e32k8 250 (~1805 ms/step, est. ~5h). b1/b10 already filled. No failures or duplicates.
- 2026-11-18 08:22 autopilot: running: b0.1 8750/10000, e8k2 7625, e16k4 8000, e32k8 1250. No failures or duplicates; nothing new to fill.
- 2026-11-18 08:52 autopilot: running: b0.1 9750/10000, e8k2 8750, e16k4 9000, e32k8 2125. No failures or duplicates; nothing new to fill.
- 2026-11-18 08:58 autopilot: b0.1 DONE (val 4.0474, 1501.9 ms/step). All four runs for Q2(b) done (b=0: 3.8535, 0.1: 4.0474, 1: 3.9927, 10: 3.8469). Still running: e8k2, e16k4, e32k8. Report regenerated.
- 2026-11-18 09:24 autopilot: e16k4 DONE (val 3.8164, 1646.8 ms/step). e8k2 at 9750/10000, e32k8 at 3125. Report regenerated.
- 2026-11-18 09:24 autopilot: done: dense, b0, b0.1, b1, b10, e16k4. Running: e8k2 9750/10000, e32k8 3125. No failures or duplicates; nothing new to fill.
- 2026-11-18 09:29 autopilot: e8k2 DONE (val 3.8336, 1577.7 ms/step). Only e32k8 still running (~3000/10000). Report regenerated.
- 2026-11-18 autopilot: all runs except e32k8 done; plots for q2a/q2b/q2c/q3 generated (figures/), Q2(a)/(b) observations and router-gradient facts written; conclusions and Q3/Q4 text still TBD.
- 2026-11-18 10:22 autopilot: only e32k8 left, 5000/10000 (~1796 ms/step, est. finish ~12:40). No failures; nothing new to fill.
- 2026-11-18 autopilot: wrote Q3(b),(c) with figures 7-9 (dense vs MoE b=10: per token MoE -0.0186, per time dense better). Q4 and 2(c) conclusions still TBD (waiting on e32k8).
- 2026-11-18 10:54 autopilot: only e32k8 left, 5875/10000 (~1796 ms/step, est. finish ~12:40). No failures; nothing new to fill.
- 2026-11-18 11:22 autopilot: only e32k8 left, 6875/10000 (~1796 ms/step, est. finish ~12:40). No failures; nothing new to fill.
- 2026-11-18 11:52 autopilot: only e32k8 left, 7750/10000 (~1796 ms/step, est. finish ~13:00). No failures; nothing new to fill.
- 2026-11-18 12:22 autopilot: only e32k8 left, 8750/10000 (~1796 ms/step, est. finish ~13:00). No failures; nothing new to fill.
- 2026-11-18 12:52 autopilot: only e32k8 left, 9625/10000 (~1796 ms/step, ~11 min to go). No failures; nothing new to fill.
- 2026-11-18 13:03 autopilot: e32k8 DONE (val 3.8699, 1795.7 ms/step). All 8 runs complete. Q4 plots submitted (job 11975451).
- 2026-11-18 autopilot: all 8 runs done; Q4 plots (figures/q4) and Q4(c),(d), 2(c) text written; no TBD left in report.md. Report regenerated; needs final proofread.
