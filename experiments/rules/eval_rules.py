# -*- coding: utf-8 -*-
"""Evaluate practice-rule designs with SOLWEIG (V0 = training setting, SiteProblem.check).
Usage: python eval_rules.py <site> <tree> <n_processes> [designs.jsonl]
Results in rules_v2_out/<site>__<tree>.json (directory overridable with RULES_OUT): cool_A, cool_B and spacing /
candidate-cell checks for every design, plus ref0 (greedy recomputed; must match greedy_A in the npz).
Claiming and atomic writes as in e4.py. Environment: SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0."""
import json, os, socket, sys, time, traceback
import multiprocessing as mp
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e123"))
import e123_lib as L  # noqa: E402
_P = None

def _init(site, tree):
    global _P
    _P = L.load_problem(site, tree)

def _eval(pos):
    pos = [tuple(int(v) for v in q) for q in pos]
    for k in range(3):
        try:
            r = _P.check(pos)
            return {"cool_A": float(r["cool_A"]), "cool_B": float(r.get("cool_B", float("nan")))}
        except Exception as e:
            if k == 2:
                return {"cool_A": float("nan"), "cool_B": float("nan"), "eval_error": repr(e)[:300]}   # a single failed design is only recorded as NaN
            time.sleep(20)

def main(site, tree, nproc, dfile):
    here = Path(__file__).resolve().parent
    outd = here / os.environ.get("RULES_OUT", "rules_v2_out"); outd.mkdir(exist_ok=True)
    fout, lock = outd / f"{site}__{tree}.json", outd / f"{site}__{tree}.lock"
    if fout.exists() and json.loads(fout.read_text()).get("done"):
        print("skip done", site, tree); return
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, f"{socket.gethostname()} {os.getpid()}".encode()); os.close(fd)
            break
        except FileExistsError:
            try:
                host, pid = lock.read_text().split()
                stale = host == socket.gethostname() and not os.path.exists(f"/proc/{pid}")
            except Exception:
                stale = False
            if stale:
                lock.unlink(missing_ok=True); continue     # lock left by a dead process on this machine: take over
            print("skip locked", site, tree); return
    else:
        return
    R = {"site": site, "tree": tree, "host": socket.gethostname()}
    def save():
        tmp = fout.with_suffix(f".{socket.gethostname()}.{os.getpid()}.tmp"); tmp.write_text(json.dumps(R)); tmp.replace(fout)
    t0 = time.time()
    try:
        D = [json.loads(l) for l in open(dfile)]
        D = [d for d in D if d["site"] == site and d["tree"] == tree]
        mf = Path(dfile.replace("_designs.jsonl", "_manifest.json"))
        if mf.exists():
            m = json.loads(mf.read_text()); R["ver"] = m["ver"]
            assert len(D) == m["counts"][f"{site}__{tree}"], f"design count mismatch: {len(D)} vs {m['counts'][f'{site}__{tree}']}"
        assert D, "no designs"
        p = L.load_problem(site, tree)
        z = np.load(L.data_path("policy/exported_fix2") / f"{site}__{tree}.npz")
        ref = (z["greedy_tp_pos"] if "greedy_tp_pos" in z.files else z["greedy_pos"]).tolist()
        cm = p.candidate_mask
        for d in D:
            pos = [tuple(int(v) for v in q) for q in d["pos"]]
            d["spacing_ok"] = bool(p.spacing_ok(pos)); d["cand_ok"] = bool(all(cm[r, c] for r, c in pos))
        with mp.get_context("spawn").Pool(nproc, initializer=_init, initargs=(site, tree)) as pool:
            res = pool.map(_eval, [ref] + [d["pos"] for d in D], chunksize=1)
        R["ref0"] = res[0]["cool_A"]; R["greedy_A"] = float(z["greedy_A"]); R["ref0_dev"] = abs(R["ref0"] - R["greedy_A"]) / R["greedy_A"]
        R["designs"] = [{**d, **r} for d, r in zip(D, res[1:])]
        R["done"] = True; R["minutes"] = (time.time() - t0) / 60
        save()
    except Exception:
        R["error"] = traceback.format_exc()[-1500:]; save(); raise
    finally:
        lock.unlink(missing_ok=True)
    g = R["greedy_A"]
    agg = {}
    for d in R["designs"]: agg.setdefault(d["rule"], []).append(d["cool_A"] / g)
    print("done", site, tree, {k: round(float(np.nanmean(v)), 3) for k, v in agg.items()}, f"dev {R['ref0_dev']:.1e}", flush=True)

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else str(Path(__file__).resolve().parent / "rules_v2_designs.jsonl"))
    os._exit(0)
