---
title: "CS 6180 Homework 2: MoE Training"
author: "Jian Zhang"
---

## 0. Setup and run summary

All runs use the starter code (4 layers, d = 768, 6 heads, ~328M training tokens, 10,000 steps, 32 x 1024 tokens per step, Muon for block parameters, AdamW for embedding and lm_head, fp32, seed 0). Checkpoints were disabled except for the final step (`--save_every 0`).

**Hardware note.** All runs were trained on one V100-SXM2 GPU each. Because the `courses-gpu` partition had a very long queue, the runs below marked "short" were submitted to the `short` partition, which has V100-SXM2 nodes of the same type. Several runs were therefore trained concurrently (more than two at a time). Runs of the same GPU type are comparable in wall-clock time, but step times can be slightly affected by other jobs sharing the node; this is a caveat for all timing results. The `nvidia-smi` header in each run's log confirms Tesla V100-SXM2-32GB for all 8 runs.

| Run | E | k | expert hidden | b | device batch | Partition | Status |
|---|---|---|---|---|---|---|---|
| dense | 1 | 1 | 3072 | - | 32 | courses-gpu | done |
| e4k1_b0 | 4 | 1 | 3072 | 0 | 32 | courses-gpu | done |
| e4k1_b1 | 4 | 1 | 3072 | 1 | 32 | short | done |
| e4k1_b10 | 4 | 1 | 3072 | 10 | 32 | short | done |
| e4k1_b0.1 | 4 | 1 | 3072 | 0.1 | 32 | courses-gpu | done |
| e8k2 | 8 | 2 | 1536 | 0 | 16 | courses-gpu | done |
| e16k4 | 16 | 4 | 768 | 0 | 16 | short | done |
| e32k8 | 32 | 8 | 384 | 0 | 16 | short | done |

## Table of final validation losses (all runs)

| Run | Final val loss (step 10000) | Best val loss (step) | Avg step time (ms) |
|---|---|---|---|
| dense | 3.8655 | 3.8655 (10000) | 1356.1 |
| e4k1_b0 | 3.8535 | 3.8535 (10000) | 1517.2 |
| e4k1_b0.1 | 4.0474 | 4.0474 (10000) | 1501.9 |
| e4k1_b1 | 3.9927 | 3.9927 (10000) | 1523.4 |
| e4k1_b10 | 3.8469 | 3.8469 (10000) | 1523.2 |
| e8k2 | 3.8336 | 3.8336 (10000) | 1577.7 |
| e16k4 | 3.8164 | 3.8164 (10000) | 1646.8 |
| e32k8 | 3.8699 | 3.8699 (10000) | 1795.7 |

In all finished runs the lowest validation loss is at the last step (the learning rate is annealed over the last 2857 steps), so best and final values coincide so far. Single seed per configuration. No noise floor was estimated: each configuration was run once, so differences of a few thousandths (for example b = 10 versus b = 0) are not interpreted as significant.

## 1. Setup

Done. The environment was created on the cluster with `setup.sh`, the data are the ~400M-token fineweb subset, and the blogpost was read. Key facts used below: with top-1 routing and renormalization over the selected experts, the gate equals p/p = 1, so the cross-entropy loss gives the router no gradient. The fix is a "null expert" with bias b.

## 2. Reproduce the null-expert observation (E = 4, k = 1)

### 2(a) No null expert (b = 0)

**Figure 1.** Router gradient norm from the cross-entropy loss (top row) and from the load-balancing loss (bottom row), per layer, for E = 4, k = 1, b = 0.

![](figures/q2a/router_grad_norms.png){width=100%}

**Figure 2.** Expert utilization (share of token assignments per expert, times E, averaged over layers; 1 = perfectly balanced).

![](figures/q2a/expert_utilization.png){width=60%}

**Observation.** The cross-entropy gradient norm of the router is of order 1e-10 to 1e-9 in every layer, i.e. numerically zero (floating-point round-off), for the whole run. The load-balancing gradient norm is of order 1e-2 to 1e-1, about eight orders of magnitude larger, and decays during training. Expert utilization is almost perfectly balanced: after a short transient at the start (individual experts between about 0.79 and 1.18 of the balanced share), all four experts stay at 1.00 up to small fluctuations. So the router is trained only by the load-balancing loss, which keeps the load uniform but gives it no information about which expert is useful for which token.

**Explanation.** The code computes the gate as

```
probs = softmax(router(x));  gate, idx = topk(probs, k)
gate = gate / (gate.sum(-1) + b)
```

For k = 1 and b = 0 this is gate = p / p = 1 for every token, independent of the router logits. The expert output is multiplied by exactly 1, so d(loss_CE)/d(router logits) = 0. The router receives gradient only from the load-balancing loss (coefficient 0.01), which pushes toward uniform utilization but carries no information about which expert is better for a token.

### 2(b) Search for b

Tried b in {0.1, 1, 10} (plus b = 0). Here b is in probability units: the gate is g = p / (p + b).

| b | Final val loss | Best val loss |
|---|---|---|
| 0 | 3.8535 | 3.8535 (10000) |
| 0.1 | 4.0474 | 4.0474 (10000) |
| 1 | 3.9927 | 3.9927 (10000) |
| 10 | 3.8469 | 3.8469 (10000) |

Best b among the values tried (lowest final validation loss): b = 10 (3.8469). All four runs for this question have finished. Note that the dependence on b is not monotonic: b = 0.1 and b = 1 are worse than b = 0. See 2(c).

### 2(c) Best b versus b = 0

**Figure 3.** Validation loss for all values of b (second half of training).

![](figures/q2b/val_loss_zoom.png){width=70%}

**Figure 4.** Validation loss, best b (b = 10) versus b = 0 (second half of training).

![](figures/q2c/val_loss_zoom.png){width=70%}

**Figure 5.** Router gradient norms, b = 0 versus b = 10 (top: cross-entropy, bottom: load-balancing).

![](figures/q2c/router_grad_norms.png){width=100%}

**Figure 6.** Expert utilization, b = 0 versus b = 10.

![](figures/q2c/expert_utilization.png){width=100%}

**Router gradients (from Figure 5).** With b = 10 the cross-entropy gradient norm of the router is of order 3e-3 to 2e-2 in all layers, decaying slowly during training, while with b = 0 it is zero. The load-balancing gradient norm is larger with b = 10 than with b = 0 in layers 0 to 2 for most of training; in layer 3 the two are similar, apart from an early spike (about 0.3) with b = 0.

**Utilization (from Figure 6).** With b = 0 the load stays balanced at 1.00 for all experts. With b = 10 it becomes unbalanced as training proceeds (layer-averaged): one expert grows to about 1.27 times its balanced share, and the others drop to about 0.86 to 0.93, even though the load-balancing loss is still active (coefficient 0.01).

**Do we reproduce the blogpost?** Partly. The mechanism is reproduced: with b = 0 the cross-entropy gradient to the router is numerically zero, and with b > 0 it is not (Figure 5). The performance effect is much smaller than in the blogpost. The blogpost reports that the buggy top-1 model (b = 0) is about 1% better than dense and that the null expert brings this to about 2%. Here, b = 0 is 0.31% better than dense (3.8535 versus 3.8655), and the best b (b = 10, 3.8469) is 0.17% better than b = 0 and 0.48% better than dense. The gain from the null expert (0.0066 in loss) is small, and with one seed per setting I cannot tell whether it is larger than run-to-run noise. The blogpost's model is larger (12 layers, 2.4B tokens), so a different size of effect is not surprising, but I did not test this.

Two other results should be stated. First, the dependence on b is not monotonic and large: b = 0.1 and b = 1 are clearly worse than b = 0 (4.0474 and 3.9927 versus 3.8535, i.e. 0.14 to 0.19 higher), far larger than the 0.0066 difference above. Second, with b = 10 the load becomes less balanced (Figure 6). I did not run controls that would explain the non-monotonic dependence; one candidate is the output-scale effect described below, which I have not tested.

**How the null expert changes the router gradient.** With b > 0, g = p / (p + b), so dg/dp = b / (p + b)^2 > 0. The expert output now depends on the router probability, and the cross-entropy loss sends a gradient to the router through p. For b -> 0 this sensitivity vanishes (the buggy case); for large b, g is approximately p / b, which is Switch-Transformer-style top-1 gating (gate = p, no renormalization) with an output scale 1 / b.

**Caveat.** b also scales the MoE output by about p / (p + b), which changes the effective step size of the experts on the residual stream under Muon. So a sweep over b mixes "the router gets a CE gradient" with "the MLP output scale". The best b here (10) equals the blogpost's value, but the non-monotonic results above show that the scale effect cannot be excluded as a contributing factor. A control run with the same output scale but no router gradient was not done.

## 3. Dense versus MoE

### 3(a) Parameter counts (excluding embedding and lm_head)

Per layer: attention 4 d^2 = 2,359,296 (4 layers: 9,437,184). One expert MLP: 2 d h = 2 x 768 x 3072 = 4,718,592. Router: d x E.

| Model | Total | Activated | Source |
|---|---|---|---|
| Dense (1 expert, k = 1) | 28,314,624 | 28,314,624 | log |
| MoE E = 4, k = 1 | 84,946,944 | 28,323,840 | log |

The two activated counts agree up to the router weights: the MoE router has 768 x 4 x 4 layers = 12,288 parameters versus 3,072 for the (degenerate) one-expert router in the dense model, a difference of 9,216 parameters (0.03%). Expert and attention parameters are identical. Embedding and lm_head: 77,266,944 for both.

### 3(b) Training curves

**Figure 7.** Validation loss versus training tokens, dense versus MoE (E = 4, k = 1, b = 10).

![](figures/q3/val_loss.png){width=60%}

**Figure 8.** Validation loss versus wall-clock training time (`train_time`, which excludes validation and the router-gradient probe).

![](figures/q3/val_loss_vs_time.png){width=60%}

**Figure 9.** Difference in validation loss, MoE minus dense, at each evaluation (negative = MoE better).

![](figures/q3/val_loss_diff.png){width=60%}

### 3(c) Does MoE win?

**Per training token (Figure 7, Figure 9): MoE is slightly better.** The final validation loss is 3.8469 for MoE versus 3.8655 for dense, a difference of 0.0186 (0.5%). MoE is below dense at 79 of the 81 evaluations, with a mean difference of -0.0104 after the first 500 steps. The difference is not stable: it ranges from -0.046 to +0.021, and there is a single evaluation around 240M tokens where MoE is worse by 0.021, larger than the final gap. With one seed per model I cannot say how much of the 0.0186 is run-to-run noise.

**Per wall-clock time (Figure 8): dense is better.** Dense trains at 1356 ms/step and MoE at 1523 ms/step (12% slower), so dense finishes 10,000 steps in 13,547 s (3.76 h) and MoE in 15,216 s (4.23 h). At the time dense finishes (13,547 s), the closest MoE evaluation (step 8875, at 13,503 s) has a validation loss of 3.9289, which is 0.063 worse than dense's 3.8655. MoE first reaches a loss at or below dense's final loss at step 9625 (3.8629), after 14,645 s (4.07 h), about 8% more time than dense needed. Note that the MoE value at 13,503 s comes from a point in the middle of a fixed learning-rate schedule (the learning rate is still being annealed), not from a separate run with a shorter budget.

**Do the two plots tell the same story? No.** Per token MoE is ahead by a small margin; per second dense is ahead, because the extra time per step outweighs the small gain per token.

**Why.** Both models have the same number of activated parameters (28.3M excluding embeddings, Section 3(a)), so per token they spend about the same FLOPs. MoE has about three times more total parameters (84.9M), which gives extra capacity, consistent with its slightly lower loss per token. But MoE is slower per step: the router adds a small cost, and the starter code dispatches tokens with a Python loop over experts (`torch.nonzero` forces a host-device synchronization, followed by gather and `index_add_`), whose cost is largely independent of FLOPs. The time cost is an implementation effect; a batched dispatch would reduce it, and then the two plots would be closer. In this setting (4 layers, ~328M tokens, one seed) the MoE advantage per token is small, so I would not claim that MoE wins.

## 4. Best MoE configuration

### 4(a) Expert hidden dimension

Keeping total and activated parameters fixed requires E x h = 4 x 3072 = 12,288 and k x h = 3072.

| E | k | expert hidden h | Total (non-embedding) | Activated (non-embedding) |
|---|---|---|---|---|
| 1 (dense) | 1 | 3072 | 28,314,624 | 28,314,624 |
| 4 | 1 | 3072 | 84,946,944 | 28,323,840 |
| 8 | 2 | 1536 | 84,959,232 | 28,336,128 |
| 16 | 4 | 768 | 84,983,808 | 28,360,704 |
| 32 | 8 | 384 | 85,032,960 | 28,409,856 |

Expert parameters are exactly equal in all MoE configurations (75,497,472 total, 18,874,368 activated). The small differences come only from router size (768 x E per layer), at most 0.3%.

### 4(b) Why the null expert is not needed for k >= 2

With k >= 2 the gate is g_i = p_i / sum over the selected experts of p_j. This is a ratio over only a subset of the probabilities, so it still depends on the router logits: increasing the logit of one selected expert changes the relative weight between the selected experts. Only for k = 1 does the denominator equal the numerator, so g = 1 identically. Hence for k >= 2 the cross-entropy loss does give the router a gradient (it learns how to weight the selected experts, and through the top-k selection which experts to choose). Runs for k >= 2 use b = 0.

### 4(c) Comparison of the four configurations

**Figure 10.** Validation loss versus tokens (second half of training).

![](figures/q4/val_loss_zoom.png){width=60%}

**Figure 11.** Expert utilization, normalized by the perfectly balanced value 1/E (1.0 = balanced), averaged over layers, one line per expert.

![](figures/q4/expert_utilization.png){width=100%}

| Config | Final val loss | Avg step time (ms) | Training time for 10,000 steps | Utilization range at end (normalized, from Figure 11) |
|---|---|---|---|---|
| E = 4, k = 1 (b = 10) | 3.8469 | 1523.2 | 4.23 h | about 0.86 to 1.27 |
| E = 8, k = 2 | 3.8336 | 1577.7 | 4.38 h | about 0.95 to 1.08 |
| E = 16, k = 4 | **3.8164** | 1646.8 | 4.57 h | about 0.72 to 1.19 |
| E = 32, k = 8 | 3.8699 | 1795.7 | 4.98 h | about 0.71 to 1.18 |

The utilization ranges are read from the figure (layer-averaged, end of training), not computed exactly.

**Loss.** At equal tokens E = 16, k = 4 is best (3.8164), then E = 8 (3.8336), E = 4 (3.8469), and E = 32 is worst (3.8699, 0.0230 worse than E = 4 and 0.0535 worse than E = 16). The curves keep this order over the second half of training (Figure 10). The differences between neighbouring configurations among E = 4, 8, 16 are 0.013 to 0.017; with one seed each I do not know how large noise is, but the ordering is consistent across the second half of training.

**Step time.** Step time grows with E: 1523, 1578, 1647 and 1796 ms, i.e. +3.6%, +8.1% and +17.9% relative to E = 4. This confounds E with the micro-batch size: E = 4 used `--device_batch_size 32` and the other three used 16 (required for k >= 4 to fit in memory; also used for E = 8 for consistency), so these runs perform two micro-batches per step. I did not run a control to separate the effect of the batch size from that of E.

**Utilization.** The load is more uneven than the 1/E target for all configurations. E = 8 is closest to balanced; E = 4 (b = 10) has one expert that takes about 1.27 times its share; E = 16 and E = 32 have some experts at about 0.7 times their share and others at about 1.2 times, and the utilization of E = 32 appears to still be changing at the end of training.


### 4(d) Best configuration and equal wall-clock time

**Figure 12.** Validation loss versus wall-clock training time for the four configurations.

![](figures/q4/val_loss_vs_time.png){width=60%}

**At equal tokens, E = 16, k = 4 is the best configuration** (3.8164).

**At equal wall-clock time the answer changes.** The runs take 4.23 h (E = 4), 4.38 h (E = 8), 4.57 h (E = 16) and 4.98 h (E = 32). Taking the evaluation closest to each reference time (the values for runs that have not finished are at a point in the middle of the fixed learning-rate schedule, not from separate runs with a shorter budget):

| Wall-clock time | E = 4, k = 1 | E = 8, k = 2 | E = 16, k = 4 | E = 32, k = 8 |
|---|---|---|---|---|
| 3.0 h | 4.1138 | 4.0971 | **4.0959** | 4.1547 |
| 3.76 h | **3.9289** | 3.9414 | 3.9718 | 4.0891 |
| 4.23 h | **3.8469** (finished) | 3.8505 | 3.8640 | 3.9881 |

At 4.23 h, E = 4 (3.8469) is ahead of E = 8 (3.8505) and E = 16 (3.8640), while E = 32 is far behind (3.9881). The gap between E = 4 and E = 8 (0.0036) is small. Early on, at 3.0 h, E = 8 and E = 16 are slightly ahead of E = 4 (by about 0.017), so the ranking at equal time depends on the budget. Only at the end, once all runs have finished their annealing, does E = 16 win per token, but it then needs 8% more time than E = 4. E = 32 is the worst under both views.

**Discussion.** More, smaller experts with larger k gave a better loss per token up to E = 16, which is consistent with finer-grained experts allowing more specialized combinations at the same number of parameters; but E = 32 got worse, so the trend does not continue (I did not test why; with hidden size 384 each expert is small, and utilization appeared to still be changing at the end, but these are hypotheses). On wall-clock time the picture shifts toward fewer experts because step time rises with E. This increase is largely an implementation effect: the starter code dispatches with a Python loop over experts that needs a host synchronization per expert, per layer, per micro-batch, plus the smaller micro-batch for E >= 8. With batched expert computation the time penalty would shrink and E = 16 would be more attractive at equal time. In this implementation, E = 16, k = 4 is best per token and E = 4 or 8 is about as good per unit time.

## Notes and limitations

- Single seed per configuration; differences below the noise floor are not interpreted.
- Wall-clock times include the effects of the Python-loop dispatch and of node sharing.
- Runs were trained concurrently on a shared partition, see the hardware note in Section 0.
