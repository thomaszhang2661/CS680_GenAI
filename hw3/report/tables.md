## Problem 1

pass@1 (164 problems, T=0): 48.8% (n=164, SE 3.9 points)

first 50 problems, T=0 (the T=0 point of Problem 2): 64.0%


## Problem 2 (first 50 problems)

| T | samples | pass@1 | SE (binomial) | pass@5 | SE (binomial) | distinct completions / problem |
|---|---|---|---|---|---|---|
| 0.0 | 1 | 64.0% | 6.8 | n/a (n=1) | - | 1.00 |
| 0.2 | 5 | 64.8% | 6.8 | 72.0% | 6.3 | 1.98 |
| 0.5 | 5 | 62.0% | 6.9 | 70.0% | 6.5 | 2.78 |
| 0.8 | 5 | 64.0% | 6.8 | 78.0% | 5.9 | 3.36 |

## Problem 3

cold first request: 15.2 tok/s (10.89 s, 166 tokens)

| request | time_total (s) | completion tokens | OTPS |
|---|---|---|---|
| 0 (cold, discarded) | 10.89 | 166 | 15.2 |
| 1 | 6.73 | 166 | 24.7 |
| 2 | 5.27 | 166 | 31.5 |
| 3 | 5.31 | 166 | 31.3 |
| 4 | 5.43 | 166 | 30.6 |
| 5 | 5.27 | 166 | 31.5 |
| 6 | 5.33 | 166 | 31.1 |
| 7 | 5.23 | 166 | 31.8 |

median of the 7 warm requests: 31.3 tok/s


## Problem 4 / 5 (aggregate OTPS = total generated tokens / wall time, 32 prompts, max_tokens 512)

| concurrency | base OTPS | base per-request OTPS (median) | ngram5 OTPS | ngram5 per-request OTPS (median) | ngram3 OTPS | ngram3 per-request OTPS (median) | rp1_base OTPS | rp1_base per-request OTPS (median) | rp1_ngram5 OTPS | rp1_ngram5 per-request OTPS (median) | rp1_ngram3 OTPS | rp1_ngram3 per-request OTPS (median) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 29.7 | 29.9 | 29.6 | 29.8 | 29.3 | 29.5 | 29.2 | 29.1 | 31.9 | 33.5 | 35.6 | 36.6 |
| 2 | 23.5 | 11.8 | 23.3 | 11.7 | 23.3 | 11.7 | 24.3 | 12.4 | 30.9 | 17.2 | 29.1 | 15.7 |
| 4 | 26.9 | 6.9 | 26.8 | 6.8 | 26.9 | 6.9 | 26.4 | 6.7 | 33.4 | 9.4 | 32.6 | 9.1 |
| 8 | 29.0 | 3.8 | 28.7 | 3.7 | 28.9 | 3.8 | 31.0 | 3.9 | 44.5 | 6.7 | 41.1 | 5.9 |
| 16 | 31.2 | 2.3 | 31.0 | 2.3 | 32.2 | 2.3 | 32.1 | 2.4 | 31.7 | 2.3 | 40.0 | 3.1 |

speedup ngram5 vs base (same concurrency): c=1: 1.00x, c=2: 0.99x, c=4: 0.99x, c=8: 0.99x, c=16: 0.99x

speedup ngram3 vs base (same concurrency): c=1: 0.99x, c=2: 0.99x, c=4: 1.00x, c=8: 1.00x, c=16: 1.03x

scaling of base: c=1: 1.00x, c=2: 0.79x, c=4: 0.91x, c=8: 0.97x, c=16: 1.05x

speedup rp1_ngram5 vs rp1_base (same concurrency): c=1: 1.09x, c=2: 1.27x, c=4: 1.27x, c=8: 1.43x, c=16: 0.99x

speedup rp1_ngram3 vs rp1_base (same concurrency): c=1: 1.22x, c=2: 1.20x, c=4: 1.24x, c=8: 1.32x, c=16: 1.25x

scaling of rp1_base: c=1: 1.00x, c=2: 0.83x, c=4: 0.90x, c=8: 1.06x, c=16: 1.10x

ngram5: reply text identical to base in 160/160 requests
server counters ngram5: drafts=0, draft tokens=0, accepted=0

ngram3: reply text identical to base in 155/160 requests
server counters ngram3: drafts=0, draft tokens=0, accepted=0

rp1_ngram5: reply text identical to rp1_base in 126/160 requests
server counters rp1_ngram5: drafts=3726, draft tokens=18605, accepted=10934, acceptance rate=0.59, mean accepted per draft=2.93

rp1_ngram3: reply text identical to rp1_base in 120/160 requests
server counters rp1_ngram3: drafts=4765, draft tokens=14295, accepted=10010, acceptance rate=0.70, mean accepted per draft=2.10

## extraction check
replies containing a code fence: 164/164
failures by result: failed: 84
