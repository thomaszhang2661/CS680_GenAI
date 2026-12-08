"""Score HumanEval samples (CPU only; runs untrusted model code, so run it inside a Slurm job).

Usage: python scripts/evaluate.py p1      # full 164 problems, T=0, plus the first 50 of them (the T=0 point of Problem 2)
       python scripts/evaluate.py p2      # first 50 problems, T in {0.2, 0.5, 0.8}, n=5, pass@1 and pass@5
Writes results/eval_<which>.json."""
import collections
import json
import math
import os
import sys

sys.path.insert(0, os.environ["HE_DIR"])
from human_eval.data import read_problems, write_jsonl
from human_eval.evaluation import evaluate_functional_correctness

R = "results"
SUBSET = f"{R}/subset50.jsonl"


def make_subset():
    probs = list(read_problems().values())[:50]
    write_jsonl(SUBSET, probs)
    return [p["task_id"] for p in probs]


def per_problem(samples_file):
    """task_id -> list of passed flags, from the *_results.jsonl the harness writes."""
    res = collections.defaultdict(list)
    for l in open(samples_file + "_results.jsonl"):
        r = json.loads(l)
        res[r["task_id"]].append(bool(r["passed"]))
    return res


def distinct(samples_file):
    by = collections.defaultdict(list)
    for l in open(samples_file):
        s = json.loads(l)
        by[s["task_id"]].append(s["completion"])
    return sum(len(set(v)) for v in by.values()) / len(by)


def score(name, samples_file, ks, problem_file=None):
    kw = {"problem_file": problem_file} if problem_file else {}
    r = evaluate_functional_correctness(samples_file, k=ks, n_workers=4, timeout=5.0, **kw)
    pp = per_problem(samples_file)
    N = len(pp)
    rates = [sum(v) / len(v) for v in pp.values()]
    p1 = sum(rates) / N
    out = {"name": name, "problems": N, "samples_per_problem": sum(len(v) for v in pp.values()) / N,
           "harness": {k: float(v) for k, v in r.items()},
           "pass@1": p1,
           "se_binomial": math.sqrt(p1 * (1 - p1) / N),
           "se_across_problems": (sum((x - p1) ** 2 for x in rates) / (N - 1)) ** 0.5 / math.sqrt(N),
           "mean_distinct_completions": distinct(samples_file)}
    print(json.dumps(out), flush=True)
    return out


def main():
    which = sys.argv[1]
    ids = make_subset()
    res = []
    if which == "p1":
        res.append(score("p1_full164_T0", f"{R}/p1_samples.jsonl", [1]))
        sub = f"{R}/p1_first50_T0.jsonl"
        rows = [json.loads(l) for l in open(f"{R}/p1_samples.jsonl")]
        write_jsonl(sub, [r for r in rows if r["task_id"] in set(ids)])
        res.append(score("p1_first50_T0", sub, [1], SUBSET))
    else:
        for t in ["0.2", "0.5", "0.8"]:
            f = f"{R}/p2_T{t}.jsonl"
            if os.path.exists(f):
                res.append(score(f"p2_T{t}", f, [1, 5], SUBSET))
    json.dump(res, open(f"{R}/eval_{which}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
