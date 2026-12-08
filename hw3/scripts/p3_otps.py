"""Problem 3: per-request time with curl, OTPS = completion tokens / total time.
The first request after server start is cold: report it separately, discard it, then take the median of N more.

Usage: python scripts/p3_otps.py [temperature=0.0] [repeats=7] [max_tokens=256]"""
import json
import os
import statistics
import subprocess
import sys

sys.path.insert(0, os.environ["HE_DIR"])
from human_eval.data import read_problems

from lib import INSTR, MODEL, SYSTEM, URL


def one(body, tmp):
    p = subprocess.run(["curl", "--noproxy", "*", "-s", "-o", tmp, "-w", "%{time_total}", URL,
                        "-H", "Content-Type: application/json", "-d", body],
                       capture_output=True, text=True, check=True)
    t = float(p.stdout)
    toks = json.load(open(tmp))["usage"]["completion_tokens"]
    return t, toks


def main():
    temp = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    max_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 256
    prompt = INSTR + read_problems()["HumanEval/0"]["prompt"]
    body = json.dumps({"model": MODEL, "messages": [{"role": "system", "content": SYSTEM},
                                                    {"role": "user", "content": prompt}],
                       "temperature": temp, "max_tokens": max_tokens})
    tmp = f"results/p3_resp_{os.getpid()}.json"
    rows = []
    for i in range(reps + 1):
        t, toks = one(body, tmp)
        rows.append({"i": i, "cold": i == 0, "time_s": t, "tokens": toks, "otps": toks / t})
        print(rows[-1], flush=True)
    os.remove(tmp)
    meas = rows[1:]
    summary = {"temperature": temp, "max_tokens": max_tokens, "repeats": reps,
               "cold_first": rows[0], "median_otps": statistics.median(r["otps"] for r in meas),
               "median_time_s": statistics.median(r["time_s"] for r in meas),
               "median_tokens": statistics.median(r["tokens"] for r in meas),
               "min_otps": min(r["otps"] for r in meas), "max_otps": max(r["otps"] for r in meas),
               "rows": rows}
    json.dump(summary, open("results/p3_otps.json", "w"), indent=1)
    print("MEDIAN OTPS", summary["median_otps"], flush=True)


if __name__ == "__main__":
    main()
