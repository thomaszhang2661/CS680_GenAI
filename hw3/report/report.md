---
title: "CS680 Homework 3 — Serving Qwen1.5-MoE-A2.7B-Chat with vLLM on a V100"
author: "Jian Zhang"
geometry: margin=0.9in
fontsize: 10pt
colorlinks: true
---

# 0. Setup and deviations

**Stack.** vLLM 0.11.0, transformers 4.57.6, Python 3.13.5, `Qwen/Qwen1.5-MoE-A2.7B-Chat` (14.3 B parameters, 2.7 B active). One Tesla V100-SXM2-**32 GB** (driver 545.23), on the Explorer cluster, `sharing` partition, nodes d309x. Server command (all runs):

`vllm serve Qwen/Qwen1.5-MoE-A2.7B-Chat --dtype float16 --gpu-memory-utilization 0.92 --max-model-len 4096 --max-num-seqs 16 --port <P>`

All requests go to `/v1/chat/completions` (system prompt "You are a precise coding assistant."; the user message is "Complete the following Python function. Reply with the complete function, including its signature, in a single python code block (a fenced block)." followed by the HumanEval prompt).

**Deviations, stated honestly.**

1. *Port.* My GPU jobs can share one node, so each job uses its own port, 8000 + (job id mod 1000), instead of 8000. My first batch of runs all used port 8000 on the same node, their requests got mixed up (one job crashed), and I **discarded that whole batch** and reran everything. Only the reruns are reported.
2. *Server default sampling.* The model's `generation_config.json` is applied by vLLM as default sampling parameters (temperature 0.7, top-p 0.8, top-k 20, **`repetition_penalty` 1.05**). I always send `temperature` explicitly (0.0 for greedy), but top-p, top-k and the repetition penalty stayed at those defaults in Problems 1-4. This matters for Problem 5 (below).
3. *Harness.* The `exec(check_program, exec_globals)` line in `human_eval/execution.py` of the clone I used was already active (not commented out). I read the safety comment above it (untrusted model code; sandbox it). Evaluation ran inside a Slurm CPU job, not on a login node. I used the harness through `PYTHONPATH` without `pip install -e`.
4. *Queue constraints.* Jobs were split into small units (one per problem/temperature, 15-30 min each) because the shared GPU pool allows few of my jobs at once. Each Problem 4/5 point is a **single run** (no repeats), so I treat differences below about 10% as noise (the warm single-stream OTPS in Problem 3 varies 24.7-31.8 tok/s across seven requests).

# Problem 1 — pass@1 on all 164 problems (T = 0)

**Code extraction.** Each problem is sent alone (one request at a time, `temperature=0`, `max_tokens=1024`). From the reply I (1) take the content of the *first fenced code block* (any language tag; if the fence is never closed, everything after the opening fence; if there is no fence, the whole reply), (2) parse it with `ast` and keep only top-level imports, function/class definitions and assignments, so example calls, `print`s and `if __name__ == "__main__"` blocks that the model appended cannot run, and (3) use `"\n\n" + code` as the completion. The harness executes prompt + completion + tests; since the model repeats the full function at column 0, the new definition overrides the prompt's stub. All 164 replies contained a code fence, and all 84 failures are plain wrong answers (`failed`), none are syntax errors or timeouts, so extraction is not the limiting factor.

**Result: pass@1 = 48.8 % (80 / 164)**, standard error 3.9 points, inside the expected 35-50 % range. Samples are in `results/p1_samples.jsonl` (raw replies in `p1_raw.jsonl`). The first 50 problems alone give 64.0 %, so the first 50 problems are easier than average, and this is the T = 0 point of Problem 2.

# Problem 2 — temperature sweep on the first 50 problems

Same `subset50.jsonl` for every temperature. T = 0.2, 0.5, 0.8: `n = 5` samples per problem from one request with the `n` parameter. T = 0: one sample, reused from the first 50 problems of Problem 1 (same prompt, greedy). Error bars: SE $\approx$ √(p(1−p)/50).

| T | samples/problem | pass@1 | SE | pass@5 | SE | distinct completions per problem (of 5) |
|---|---|---|---|---|---|---|
| 0.0 | 1 | 64.0 % | 6.8 | n/a | – | 1 |
| 0.2 | 5 | 64.8 % | 6.8 | 72.0 % | 6.3 | 1.98 |
| 0.5 | 5 | 62.0 % | 6.9 | 70.0 % | 6.5 | 2.78 |
| 0.8 | 5 | 64.0 % | 6.8 | 78.0 % | 5.9 | 3.36 |

![pass@k versus temperature (error bars: √(p(1−p)/50))](fig_passk.png){width=62%}

**Reading.** pass@1 is flat (62-65 %) and all differences are far inside one standard error (about 7 points). pass@5 is higher than pass@1 at every temperature, as expected, and is highest at T = 0.8 (78 %, more diverse samples), but the 70 → 78 % change is again only about one SE, so I do not claim a trend. The number of distinct completions per problem (counted on the extracted code strings) rises clearly and monotonically with T: 1 → 1.98 → 2.78 → 3.36. At T = 0.2 the five samples are often identical, so sampling adds little.

**Why pass@5 at T = 0 is meaningless.** Greedy decoding is deterministic, so the five "samples" are the same completion: either all five pass or all five fail, pass@5 = pass@1 and there is no extra information (here I only drew one sample, and an estimator with n < k cannot even be computed).

**Why the unbiased estimator.** pass@k is the probability that at least one of k independent samples is correct. Taking exactly k samples and checking whether any is correct gives a high-variance estimate, and plugging the success rate p̂ = c/n into 1 − (1 − p̂)^k is *biased* (it underestimates, since E[(1 − p̂)^k] > (1 − p)^k). The estimator 1 − C(n − c, k) / C(n, k), computed from n >= k samples of which c are correct, is the exact probability that a random size-k subset of the n samples contains a correct one; it is unbiased, and it uses all n samples. With n = k = 5 it reduces to "1 if any of the five passed". That is what the harness computes, and the table uses it.

# Problem 3 — single-request OTPS

Method: `curl -s -w "%{time_total}"` against the chat endpoint, OTPS = `usage.completion_tokens` / `time_total`. Prompt: HumanEval/0 (same prompt every time), `temperature=0`, `max_tokens=256`; one server, one request at a time, 8 requests in total.

| request | time_total (s) | completion tokens | OTPS (tok/s) |
|---|---|---|---|
| 0 (cold, **discarded**) | 10.89 | 166 | 15.2 |
| 1 | 6.73 | 166 | 24.7 |
| 2 | 5.27 | 166 | 31.5 |
| 3 | 5.31 | 166 | 31.3 |
| 4 | 5.43 | 166 | 30.6 |
| 5 | 5.27 | 166 | 31.5 |
| 6 | 5.33 | 166 | 31.1 |
| 7 | 5.23 | 166 | 31.8 |

**Reported number: median of requests 1-7 = 31.3 tokens/s.** The first request is roughly half as fast (15.2 tok/s), because it pays one-time costs (first use of the compiled graphs and kernels and cache warm-up), and request 1 is still slightly slow. I report the median because it is not moved by those slow warm-up requests.

# Problem 4 — OTPS versus concurrency

Method: the first 32 HumanEval prompts, `temperature=0`, `max_tokens=512`, `c` requests in flight (thread pool); aggregate OTPS = total completion tokens / wall time. A full warm-up pass over the 32 prompts is run first and discarded. (My first version warmed up with two short requests only; its c = 1 point was too low, 17.9 tok/s, since it was the only level that saw the prompts cold. I fixed that and reran; the old run is kept in `results/p4_v1_nowarm/`.)

| concurrency | aggregate OTPS (tok/s) | median per-request OTPS | speed-up vs c = 1 |
|---|---|---|---|
| 1 | 29.7 | 29.9 | 1.00× |
| 2 | 23.5 | 11.8 | 0.79× |
| 4 | 26.9 | 6.9 | 0.91× |
| 8 | 29.0 | 3.8 | 0.97× |
| 16 | 31.2 | 2.3 | 1.05× |

(`repetition_penalty=1.0` rerun, Problem 5 baseline: 29.2, 24.3, 26.4, 31.0, 32.1 tok/s, the same picture.)

![OTPS versus concurrency (V100, fp16). All curves overlap except where speculative decoding helps, see Problem 5.](fig_otps.png){width=62%}

**The curve is essentially flat: batching gives no throughput gain here.** Sixteen concurrent requests produce about as many tokens per second in total as one request, so each request is about 13× slower (2.3 vs 29.9 tok/s). What the server log says:

* **KV cache.** From `serve.log`: model loading takes 26.67 GiB, leaving *Available KV cache memory 2.19 GiB*, i.e. **GPU KV cache size 11,952 tokens** and **Maximum concurrency for 4,096 tokens per request: 2.92×**. This matches the model's KV size (24 layers × 2 × 16 heads × 128 × 2 bytes = 0.1875 MiB per token; 2.19 GiB / 0.1875 MiB $\approx$ 11.96 k tokens). So for full-length (4096-token) requests only about 2.9 fit at once, and with 16 such requests vLLM would queue or preempt. In this experiment the requests are short (about 250 prompt + 120 generated tokens), and the log shows 16 running requests, 0 waiting, and KV usage never above 27 %. So **the KV cache is not what limits this curve**; it would limit long-context concurrency (the real concurrency ceiling is the KV pool, not `--max-num-seqs 16`).
* **MoE routing.** The model has 60 routed experts per layer (top-4 per token) plus a shared expert. A single decoding token only reads 4 routed experts + the shared expert. A batch of different tokens routes to different experts: if routing were uniform, 16 tokens would touch about 60 × (1 − (56/60)^16) $\approx$ 40 of the 60 experts per layer (real routing is skewed, so fewer). The weight traffic per decoding step therefore grows several-fold with the batch, whereas for a dense model it stays constant, so the usual "batching is nearly free" argument does not apply. This is an estimate under a uniform-routing assumption, I did not measure expert activation.
* **What I cannot fully explain.** The expert-traffic argument alone predicts something like a 2-3× aggregate gain at c = 16, not 1.05×. My single-stream speed (about 32 ms per token) is also far from what 3-5 GB of weight reads per token at V100 bandwidth would give. The log shows likely contributors: *"Using default MoE config … config file not found for Tesla_V100-SXM2-32GB"* (untuned Triton MoE kernel), the **FlexAttention** backend (V100 has no FlashAttention/FlashInfer path), and only piece-wise CUDA graphs. I did not run a profiler, so this part is a hypothesis. The dip at c = 2 (0.79×) is within my single-run noise.

# Problem 5 — improving OTPS without increasing the batch size

**Idea: n-gram (prompt-lookup) speculative decoding**, because the V100 has no FP8 and a draft model would not fit next to the 26.7 GiB of weights. vLLM flag: `--speculative-config '{"method":"ngram","num_speculative_tokens":K,"prompt_lookup_max":4,"prompt_lookup_min":2}'` with K = 5 and K = 3. Code answers copy the signature and docstring from the prompt, which is the case n-gram lookup is good at. Same prompts, `max_tokens`, concurrency, warm-up and greedy decoding as Problem 4.

**First attempt: no effect, and the reason (a failed experiment).** My first run gave 0.99-1.03× at every concurrency, exactly like the baseline. The server counters (`/metrics`, `vllm:spec_decode_num_drafts_total`) were **0**: speculation had never run. The cause is the default sampling configuration: vLLM disables speculative decoding for any request with a repetition penalty, and Qwen's `generation_config.json` applies `repetition_penalty = 1.05` by default (Section 0, item 2). I fixed it by sending `repetition_penalty = 1.0` with every request, **for both the baseline and the speculative runs**, so the comparison is like for like. The baseline barely changes by this (c = 1: 29.7 → 29.2 tok/s).

**Result** (aggregate OTPS in tokens/s; speed-up in brackets is relative to the baseline at the same concurrency):

| concurrency | baseline (`repetition_penalty=1.0`) | n-gram, K = 5 | n-gram, K = 3 |
|---|---|---|---|
| 1 | 29.2 | 31.9 (1.09×) | 35.6 (1.22×) |
| 2 | 24.3 | 30.9 (1.27×) | 29.1 (1.20×) |
| 4 | 26.4 | 33.4 (1.27×) | 32.6 (1.24×) |
| 8 | 31.0 | 44.5 (1.43×) | 41.1 (1.32×) |
| 16 | 32.1 | 31.7 (0.99×) | 40.0 (1.25×) |

Server counters over the whole sweep: K = 5: 3,726 drafts, 18,605 draft tokens, 10,934 accepted (**acceptance 59 %**, 2.93 accepted tokens per draft); K = 3: 4,765 drafts, 14,295 draft tokens, 10,010 accepted (**acceptance 70 %**, 2.10 per draft).

**Interpretation.**

* Speculation helps: roughly 1.2-1.4× in most cells. A decoding step seems to be dominated by fixed per-step cost (weight reads, kernel launches; I did not profile this), so verifying 3-6 tokens in one step costs little more than verifying one, and with a 59-70 % acceptance rate each step yields about 2-3 tokens. Gains are largest at c = 8 (K = 5: 1.43×).
* The gain is *not* free as the batch grows: at c = 16 the K = 5 run shows no gain (0.99×), consistent with the MoE argument of Problem 4, since verifying 5 extra tokens per request across 16 requests means about 100 tokens per step, which touch many more experts. The K = 3 run still shows 1.25× at c = 16, so the 5-vs-3 difference there may be partly noise; I cannot separate the two with a single run per cell.
* Caveats: (1) one run per cell, so the 1.09× (K = 5, c = 1) and 0.99× results are within noise and only the results of 1.2× or more are clear; (2) speculative decoding is lossless in exact arithmetic, but in fp16 with different verification batch shapes the logits change slightly: **only 126/160 (K = 5) and 120/160 (K = 3) replies were byte-identical to the baseline's** greedy replies (the first, ineffective attempt gave 160/160 and 155/160), so near-ties flip; I did not rerun HumanEval with speculation, so I make no claim about accuracy; (3) the workload is 32 prompts from one distribution, and the lookup works because code replies repeat the prompt; open-ended chat would accept far fewer tokens.

# Files

`scripts/`: `lib.py` (client and code extraction), `p1_gen.py`, `p2_gen.py`, `evaluate.py` (harness scoring), `p3_otps.py`, `p4_sweep.py`, `make_assets.py` (tables/figures), `serve_common.sh` and the `job_*.sbatch` files (Slurm jobs; each runs on the `sharing` GPU or `short` CPU partition). `results/`: generated samples (`p1_*`, `p2_T*.jsonl`), evaluation outputs (`eval_p1/p2.json`, `*_results.jsonl`), OTPS data (`p3_otps.json`, `p4_*`), server logs (`serve_*.log`, KV-cache lines in `kv_lines*.txt`) and `results/p4_v1_nowarm/` (superseded first sweep, kept for transparency).
