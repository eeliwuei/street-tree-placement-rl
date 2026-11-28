# -*- coding: utf-8 -*-
"""Physics evaluation worker: reads one JSON line (site, tree type, tree positions) from stdin, reruns SOLWEIG
and writes the result back as one JSON line.

Started by the training script, not used on its own. Runs in the SOLWEIG environment.
    input:  {"id": 3, "site": "kronhuset", "tree": "small", "pos": [[r, c], ...]}
    output: {"id": 3, "cool_A": ..., "cool_B": ..., "objective": ...}
"""
import json
import os
import sys
from pathlib import Path

out = os.fdopen(os.dup(1), "w")        # dedicated result channel; all other output (solweig logs) goes to stderr
os.dup2(2, 1)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "multisite"))
from site_problem import SiteProblem  # noqa: E402

problems = {}                          # recently used sites (in order of use); beyond MAX_PROBLEMS the least recently used is dropped to bound memory
MAX_PROBLEMS = int(os.environ.get("PHYS_MAX_PROBLEMS", "12"))
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    job = json.loads(line)
    try:
        key = (job["site"], job["tree"])
        if key not in problems:
            while len(problems) >= MAX_PROBLEMS:
                problems.pop(next(iter(problems)))
            problems[key] = SiteProblem(job["site"], job["tree"], (9, 16))
        else:
            problems[key] = problems.pop(key)          # move to the end = most recently used
        res = problems[key].check(job["pos"])
        res["id"] = job["id"]
    except Exception as e:  # always answer with one line, otherwise the trainer waits forever
        res = {"id": job["id"], "error": repr(e)}
    out.write(json.dumps(res) + "\n")
    out.flush()
os._exit(0)                            # skip interpreter teardown (it segfaults there)
