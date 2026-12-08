"""Problems 4 and 5: OTPS versus the number of concurrent requests.

For each concurrency c, send the same N prompts (first N HumanEval prompts, temperature 0, same max_tokens) with c
requests in flight, and report aggregate OTPS = total generated tokens / wall time. The reply texts are saved, so
that two server configurations can be compared on the exact same work.

Usage: python scripts/p4_sweep.py <label> [levels=1,2,4,8,16] [N=32] [max_tokens=512]"""
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.environ["HE_DIR"])
from human_eval.data import read_problems

from lib import INSTR, chat

# RP1=1: send repetition_penalty=1.0 with every request. The model card default (generation_config.json) is 1.05, and
# vLLM turns speculative decoding off for requests with a repetition penalty, so Problem 5 needs RP1=1.
EXTRA = {"repetition_penalty": 1.0} if os.environ.get("RP1") == "1" else None


def main():
    label = sys.argv[1]
    levels = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "1,2,4,8,16").split(",")]
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    max_tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 512
    prompts = [INSTR + p["prompt"] for p in list(read_problems().values())[:N]]

    # warm-up, discarded: one full pass over all N prompts, so that every measured level (including c=1) sees the same
    # warm state (compiled shapes, prefix cache). The first version had no full pass and the c=1 point was too low.
    for p in prompts:
        chat(p, temperature=0.0, max_tokens=max_tokens, extra=EXTRA)

    summary = []
    for c in levels:
        t0 = time.time()
        with ThreadPoolExecutor(c) as ex:
            outs = list(ex.map(lambda p: chat(p, temperature=0.0, max_tokens=max_tokens, extra=EXTRA), prompts))
        wall = time.time() - t0
        toks = [o["usage"]["completion_tokens"] for o, _ in outs]
        lat = [dt for _, dt in outs]
        row = {"label": label, "concurrency": c, "requests": N, "max_tokens": max_tokens, "wall_s": wall,
               "total_tokens": sum(toks), "otps": sum(toks) / wall,
               "per_request_otps_median": statistics.median(t / d for t, d in zip(toks, lat)),
               "latency_median_s": statistics.median(lat)}
        summary.append(row)
        print(json.dumps(row), flush=True)
        with open(f"results/p4_{label}_c{c}.jsonl", "w") as f:
            for i, (o, dt) in enumerate(outs):
                f.write(json.dumps({"i": i, "text": o["choices"][0]["message"]["content"],
                                    "tokens": o["usage"]["completion_tokens"], "latency_s": dt}) + "\n")
    json.dump(summary, open(f"results/p4_{label}.json", "w"), indent=1)
    import subprocess  # server counters (speculative decoding acceptance etc.)
    m = subprocess.run(["curl", "--noproxy", "*", "-s", f"http://localhost:{os.environ.get('PORT', '8000')}/metrics"],
                       capture_output=True, text=True).stdout
    with open(f"results/p4_{label}_metrics.txt", "w") as f:
        f.write("".join(l + "\n" for l in m.splitlines() if "spec_decode" in l and not l.startswith("#")))


if __name__ == "__main__":
    main()
