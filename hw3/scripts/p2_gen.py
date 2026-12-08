"""Problem 2: n samples per problem at one temperature, on the first 50 HumanEval problems.

Usage: python scripts/p2_gen.py <temperature> <n> <out.jsonl> [workers=16]
One line per sample (n lines per problem). Resumable per problem."""
import collections
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.environ["HE_DIR"])
from human_eval.data import read_problems

from lib import INSTR, chat, to_completion


def main():
    temp = float(sys.argv[1])
    n = int(sys.argv[2])
    out = sys.argv[3]
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    problems = list(read_problems().items())[:50]
    have = collections.Counter()
    if os.path.exists(out):
        for l in open(out):
            if l.strip():
                have[json.loads(l)["task_id"]] += 1
    todo = [(tid, p) for tid, p in problems if have[tid] < n]
    print(f"T={temp} n={n}: {len(problems) - len(todo)} problems done, {len(todo)} to do", flush=True)

    def work(tid, p):
        res, dt = chat(INSTR + p["prompt"], temperature=temp, max_tokens=1024, n=n)
        return tid, res, dt

    with open(out, "a") as f, ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(work, tid, p) for tid, p in todo]
        for k, fu in enumerate(as_completed(futs)):
            tid, res, dt = fu.result()
            for ch in res["choices"]:
                f.write(json.dumps({"task_id": tid, "completion": to_completion(ch["message"]["content"]),
                                    "raw": ch["message"]["content"]}) + "\n")
            f.flush()
            print(f"[{k + 1}/{len(todo)}] {tid} {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
