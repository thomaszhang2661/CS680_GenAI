"""Problem 1: query all 164 HumanEval problems one at a time (temperature 0) and write the samples.

Usage: python scripts/p1_gen.py [out.jsonl]
Resumable: problems already in the output file are skipped."""
import json
import os
import sys

sys.path.insert(0, os.environ["HE_DIR"])
from human_eval.data import read_problems

from lib import INSTR, chat, to_completion


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "results/p1_samples.jsonl"
    raw_out = out.replace("samples", "raw")
    problems = read_problems()
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["task_id"] for l in open(out) if l.strip()}
    print(f"{len(problems)} problems, {len(done)} already done", flush=True)
    with open(out, "a") as f, open(raw_out, "a") as g:
        for i, (tid, p) in enumerate(problems.items()):
            if tid in done:
                continue
            res, dt = chat(INSTR + p["prompt"], temperature=0.0, max_tokens=1024)
            ch = res["choices"][0]
            text = ch["message"]["content"]
            f.write(json.dumps({"task_id": tid, "completion": to_completion(text)}) + "\n")
            f.flush()
            g.write(json.dumps({"task_id": tid, "raw": text, "latency_s": dt, "usage": res["usage"],
                                "finish_reason": ch["finish_reason"]}) + "\n")
            g.flush()
            print(f"[{i + 1}/{len(problems)}] {tid} {dt:.1f}s {res['usage']['completion_tokens']} tok", flush=True)


if __name__ == "__main__":
    main()
