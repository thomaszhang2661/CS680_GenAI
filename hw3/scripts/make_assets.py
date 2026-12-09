"""Figures and tables for the HW3 write-up, from results/*.json(l). Runs on CPU in a Slurm job.
Writes report/fig_*.png and report/tables.md (numbers pasted into the report)."""
import json
import math
import os
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "results"
O = "report"
os.makedirs(O, exist_ok=True)
L = lambda p: json.load(open(f"{R}/{p}"))
out = []

# ---- Problem 1 / 2: pass@k vs temperature --------------------------------------------------------------------------
p1 = L("eval_p1.json")
p2 = L("eval_p2.json")
by = {r["name"]: r for r in p1 + p2}
full, f50 = by["p1_full164_T0"], by["p1_first50_T0"]
out.append("## Problem 1\n")
out.append(f"pass@1 (164 problems, T=0): {100*full['pass@1']:.1f}% (n={full['problems']}, "
           f"SE {100*full['se_binomial']:.1f} points)\n")
out.append(f"first 50 problems, T=0 (the T=0 point of Problem 2): {100*f50['pass@1']:.1f}%\n")

temps = [0.0, 0.2, 0.5, 0.8]
rows = [("0.0", f50)] + [(str(t), by[f"p2_T{t}"]) for t in temps[1:]]
out.append("\n## Problem 2 (first 50 problems)\n")
out.append("| T | samples | pass@1 | SE (binomial) | pass@5 | SE (binomial) | distinct completions / problem |")
out.append("|---|---|---|---|---|---|---|")
xs, y1, e1, y5, e5 = [], [], [], [], []
for t, r in rows:
    p = r["pass@1"]
    se1 = math.sqrt(p * (1 - p) / 50)
    xs.append(float(t)); y1.append(100 * p); e1.append(100 * se1)
    if "pass@5" in r["harness"]:
        q = r["harness"]["pass@5"]; se5 = math.sqrt(q * (1 - q) / 50)
        y5.append(100 * q); e5.append(100 * se5)
        s5 = f"{100*q:.1f}%"; s5e = f"{100*se5:.1f}"
    else:
        s5, s5e = "n/a (n=1)", "-"
    out.append(f"| {t} | {'1' if t == '0.0' else '5'} | {100*p:.1f}% | {100*se1:.1f} | {s5} | {s5e} | "
               f"{r['mean_distinct_completions']:.2f} |")
plt.figure(figsize=(5.2, 3.4))
plt.errorbar(xs, y1, yerr=e1, marker="o", capsize=3, label="pass@1")
plt.errorbar(xs[1:], y5, yerr=e5, marker="s", capsize=3, label="pass@5 (n=5)")
plt.xlabel("temperature"); plt.ylabel("%  of 50 problems"); plt.ylim(40, 100); plt.grid(alpha=.3)
plt.legend(); plt.title("HumanEval first 50: pass@k vs temperature\n(error bars: sqrt(p(1-p)/50))", fontsize=9)
plt.tight_layout(); plt.savefig(f"{O}/fig_passk.png", dpi=170); plt.close()

# ---- Problem 3 -------------------------------------------------------------------------------------------------------
p3 = L("p3_otps.json")
out.append("\n## Problem 3\n")
out.append(f"cold first request: {p3['cold_first']['otps']:.1f} tok/s ({p3['cold_first']['time_s']:.2f} s, "
           f"{p3['cold_first']['tokens']} tokens)\n")
out.append("| request | time_total (s) | completion tokens | OTPS |\n|---|---|---|---|")
for r in p3["rows"]:
    out.append(f"| {r['i']}{' (cold, discarded)' if r['cold'] else ''} | {r['time_s']:.2f} | {r['tokens']} | {r['otps']:.1f} |")
out.append(f"\nmedian of the {len(p3['rows'])-1} warm requests: {p3['median_otps']:.1f} tok/s\n")

# ---- Problem 4 / 5 ---------------------------------------------------------------------------------------------------
def sweep(label):
    p = f"{R}/p4_{label}.json"
    return L(f"p4_{label}.json") if os.path.exists(p) else None

series = {k: sweep(k) for k in ["base", "ngram5", "ngram3", "rp1_base", "rp1_ngram5", "rp1_ngram3"]}
cs = [1, 2, 4, 8, 16]
out.append("\n## Problem 4 / 5 (aggregate OTPS = total generated tokens / wall time, 32 prompts, max_tokens 512)\n")
labels = [k for k, v in series.items() if v]
out.append("| concurrency | " + " | ".join(f"{k} OTPS | {k} per-request OTPS (median)" for k in labels) + " |")
out.append("|---|" + "---|---|" * len(labels))
for i, c in enumerate(cs):
    out.append(f"| {c} | " + " | ".join(f"{series[k][i]['otps']:.1f} | {series[k][i]['per_request_otps_median']:.1f}" for k in labels) + " |")
pairs = [("base", ["ngram5", "ngram3"]), ("rp1_base", ["rp1_ngram5", "rp1_ngram3"])]
for b, specs in pairs:
    if not series.get(b):
        continue
    for k in specs:
        if series.get(k):
            out.append(f"\nspeedup {k} vs {b} (same concurrency): " + ", ".join(
                f"c={c}: {series[k][i]['otps']/series[b][i]['otps']:.2f}x" for i, c in enumerate(cs)))
    out.append(f"\nscaling of {b}: " + ", ".join(
        f"c={c}: {series[b][i]['otps']/series[b][0]['otps']:.2f}x" for i, c in enumerate(cs)))
plt.figure(figsize=(5.4, 3.5))
for k, lab in [("base", "baseline (server default sampling)"), ("rp1_base", "baseline, repetition_penalty=1.0"),
               ("rp1_ngram5", "n-gram spec, 5 draft tokens"), ("rp1_ngram3", "n-gram spec, 3 draft tokens")]:
    if series.get(k):
        plt.plot(cs, [r["otps"] for r in series[k]], marker="o", label=lab)
plt.ylim(0, 60); plt.xscale("log", base=2); plt.xticks(cs, cs); plt.xlabel("concurrent requests"); plt.ylabel("aggregate OTPS (tokens/s)")
plt.grid(alpha=.3); plt.legend(fontsize=7); plt.title("Qwen1.5-MoE-A2.7B-Chat on one V100: OTPS vs concurrency", fontsize=9)
plt.tight_layout(); plt.savefig(f"{O}/fig_otps.png", dpi=170); plt.close()

def counter(text, name):
    return sum(float(l.rsplit(" ", 1)[1]) for l in text.splitlines() if l.startswith(f"vllm:spec_decode_{name}{{"))

# do the speculative runs produce the same text as their baseline? (greedy decoding: they should, up to fp16 noise)
for b, specs in pairs:
    for k in specs:
        if not (series.get(b) and series.get(k)):
            continue
        same = tot = 0
        for c in cs:
            a = [json.loads(l) for l in open(f"{R}/p4_{b}_c{c}.jsonl")]
            d = [json.loads(l) for l in open(f"{R}/p4_{k}_c{c}.jsonl")]
            same += sum(x["text"] == y["text"] for x, y in zip(a, d)); tot += len(a)
        out.append(f"\n{k}: reply text identical to {b} in {same}/{tot} requests")
        mp = f"{R}/p4_{k}_metrics.txt"
        if os.path.exists(mp):
            t = open(mp).read()
            nd, nt, na = counter(t, "num_drafts_total"), counter(t, "num_draft_tokens_total"), counter(t, "num_accepted_tokens_total")
            out.append(f"server counters {k}: drafts={nd:.0f}, draft tokens={nt:.0f}, accepted={na:.0f}"
                       + (f", acceptance rate={na/nt:.2f}, mean accepted per draft={na/nd:.2f}" if nt else ""))

# reply length / failure statistics for Problem 1
raw = [json.loads(l) for l in open(f"{R}/p1_raw.jsonl")]
key = "text" if "text" in raw[0] else list(raw[0].keys())[1]
fenced = sum("```" in str(r.get(key, "")) for r in raw)
out.append(f"\n## extraction check\nreplies containing a code fence: {fenced}/{len(raw)}")
res = [json.loads(l) for l in open(f"{R}/p1_samples.jsonl_results.jsonl")]
bad = [r for r in res if not r["passed"]]
kinds = {}
for r in bad:
    k = r["result"].split(":")[0]
    kinds[k] = kinds.get(k, 0) + 1
out.append("failures by result: " + ", ".join(f"{k}: {v}" for k, v in sorted(kinds.items(), key=lambda x: -x[1])))
open(f"{O}/tables.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
