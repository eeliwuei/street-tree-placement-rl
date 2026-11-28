# -*- coding: utf-8 -*-
"""E5 pilot: a large language model in the tree-move decisions (evaluation only, no training).
Question: if Qwen sees the true SOLWEIG result of every tree move and then reasons about which moves to try next,
does it choose better than random or rule-based selection?
Setting as in E4: V0 physics (p.check), starts from greedy ref / from policy, ROUNDS=6 rounds x B=16 proposals; all
proposals of a round are evaluated, the best is accepted only if strictly better. All arms share the same candidate
menu generator (the "menu"); they differ only in which 16 menu items they pick:
  menu_random - random picks (tests whether the selector matters; compared with the E4 random proposals it tests
                whether the menu itself matters)
  rule        - top 16 by cheap-objective (TreePlanter objective) increment
  rule_hist   - ridge regression fitted online on the evaluated history (features: dcheap, move/nudge, step size,
                cheap contribution of the tree), top 16 by predicted true gain (uses feedback, non-LLM control)
  llm         - Qwen3-32B without thinking
  llm_think   - Qwen3-32B with thinking (same sampling parameters for both: temperature 0.6, top_p 0.95; only the
                thinking switch differs)
Menu (rebuilt every round from the current design, deduplicated, designs already tried excluded):
  move:  tree i -> one of the top N_HOT hotspots of the cheap marginal map for the current design (>= crown diameter
         from the other trees, NMS radius 2)
  nudge: tree i moved 2 or 5 cells in one of 8 directions
  Action texts use absolute coordinates (hotspot numbers change every round). Before each pick the menu is shuffled
  with the arm's rng and renumbered.
If the LLM does not return 16 valid numbers: ask once more (no thinking, JSON only), then fill up at random; every
proposal is marked filled.
Usage: python e5_llm.py <site> <tree> <n_processes> [arm,arm,...]   results e5_out/<site>__<tree>.json, chat logs e5_log/.
Environment: SOLWEIG_NO_GPU=1 MS_LEAF_ON=1 MS_TREE_GROUND=0; E5_URL (default
http://127.0.0.1:18631/v1/chat/completions, an OpenAI-compatible llama.cpp server running Qwen3-32B Q4_K_M);
E5_CTX (context per slot, default 24576)."""
import hashlib
import json
import multiprocessing as mp
import os
import re
import socket
import sys
import time
import traceback
import urllib.request
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e123"))
import e123_lib as L  # noqa: E402
from e3 import cheap_pool  # noqa: E402
from e4 import load_designs  # noqa: E402

ROUNDS = int(os.environ.get("E5_ROUNDS", 6))
B = int(os.environ.get("E5_B", 16))
N_HOT = int(os.environ.get("E5_HOT", 12))
CTX = int(os.environ.get("E5_CTX", 24576))
STEPS = (2, 5)
URL = os.environ.get("E5_URL", "http://127.0.0.1:18631/v1/chat/completions")
DIRS = {"N": (-1, 0), "NE": (-1, 1), "E": (0, 1), "SE": (1, 1), "S": (1, 0), "SW": (1, -1), "W": (0, -1), "NW": (-1, -1)}
CODE_HASH = hashlib.sha1(Path(__file__).read_bytes()).hexdigest()[:12]
ARMS_ALL = ["menu_random", "rule", "rule_hist", "llm", "llm_think"]
_P = None


def _init(site, tree):
    global _P
    _P = L.load_problem(site, tree)


def _eval(pos):
    for k in range(3):
        try:
            return _P.check([tuple(int(v) for v in q) for q in pos])["cool_A"]
        except Exception:
            if k == 2:
                raise
            time.sleep(20)


def feasible(p, design):
    cm = p.candidate_mask
    for y, x in design:
        if not (0 <= y < cm.shape[0] and 0 <= x < cm.shape[1]) or not cm[y, x]:
            return False
    return p.spacing_ok(design)


def key(design):
    return json.dumps(sorted(tuple(int(v) for v in q) for q in design))


def build_menu(p, cur, tried):
    obj0 = p.objective([tuple(q) for q in cur])
    contrib = []
    for i in range(len(cur)):
        rest = [tuple(q) for j, q in enumerate(cur) if j != i]
        contrib.append(obj0 - p.objective(rest))
    hots = cheap_pool(p, [list(q) for q in cur], N_HOT)
    pix = float(p.pix)
    menu, seen = [], set(tried)
    for i in range(len(cur)):
        cands = []
        for (hy, hx) in hots:
            new = [list(q) for q in cur]
            new[i] = [int(hy), int(hx)]
            cands.append((f"move tree T{i} to hotspot (row {hy}, col {hx})", new, "move", 0))
        for d, (dy, dx) in DIRS.items():
            for s in STEPS:
                new = [list(q) for q in cur]
                new[i] = [cur[i][0] + dy * s, cur[i][1] + dx * s]
                cands.append((f"nudge tree T{i} {d} by {s * pix:g} m -> (row {new[i][0]}, col {new[i][1]})", new, "nudge", s))
        for act, new, kind, s in cands:
            k = key(new)
            if k in seen or not feasible(p, new):
                continue
            seen.add(k)
            menu.append({"act": act, "design": new, "kind": kind, "step": s, "tree": i, "contrib": contrib[i]})
    for m in menu:
        m["dcheap"] = p.objective([tuple(q) for q in m["design"]]) - obj0
    return menu, hots, contrib


def feats(m):
    return [m["dcheap"], 1.0 if m["kind"] == "move" else 0.0, float(m["step"]), m["contrib"]]


def rule_hist_pick(menu, history):
    """Ridge regression: true dK ~ features; falls back to rule with fewer than 8 history entries."""
    if len(history) < 8:
        return list(np.argsort([-m["dcheap"] for m in menu], kind="stable")[:B])
    X = np.array([h["feats"] for h in history], float)
    y = np.array([h["val"] - h["from"] for h in history], float)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    lam = 1.0 * np.eye(Z.shape[1]); lam[0, 0] = 0
    w = np.linalg.solve(Z.T @ Z + lam, Z.T @ y)
    Zm = np.c_[np.ones(len(menu)), (np.array([feats(m) for m in menu], float) - mu) / sd]
    return list(np.argsort(-(Zm @ w), kind="stable")[:B])


def _chat(body):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=2400) as r:
        return json.loads(r.read())


def parse_picks(txt, n):
    picks = []
    mm = re.findall(r'"picks"\s*:\s*\[([^\]]*)\]', txt or "")
    if mm:
        for t in re.findall(r"\d+", mm[-1]):
            v = int(t)
            if 0 <= v < n and v not in picks:
                picks.append(v)
    return picks


def llm_pick(menu, hots, contrib, cur, cur_val, a0, history, think, log, pix, seed, rd):
    lines = [f"T{i}: (row {q[0]}, col {q[1]}), cheap contribution {c:.0f}" for i, (q, c) in enumerate(zip(cur, contrib))]
    hl = [f"(row {y}, col {x})" for (y, x) in hots]
    ml = [f"[{k}] {m['act']}  (cheap estimate {m['dcheap']:+.0f})" for k, m in enumerate(menu)]
    hist = [f"round {h['round']}: {h['act']} | design before {h['from']:.4f} K -> simulated {h['val']:.4f} K "
            f"({(h['val'] - h['from']) * 1000:+.1f} mK, cheap estimate {h['dcheap']:+.0f}){' ACCEPTED' if h['acc'] else ''}"
            for h in history[-80:]]
    nt = len(cur)
    sys_msg = (f"You are helping optimise where {nt} new street trees go, to cool pedestrians on a hot summer day. "
               "A physics simulator (SOLWEIG) scores a design by the area-mean cooling of mean radiant temperature over the "
               "daytime window (higher = better, in kelvin). Each round you choose single-tree moves from a menu; all chosen "
               "moves are simulated, and the best one is kept if it beats the current design. The 'cheap estimate' is a fast "
               "shade-on-hot-ground proxy that is often wrong in ranking; the history shows the TRUE simulated results of "
               f"earlier moves (tree labels T0..T{nt - 1} keep their identity; coordinates are absolute). "
               f"Grid cells are {pix:g} m; rows increase southward, columns eastward.")
    user = (f"Current design (true cooling {cur_val:.4f} K; the starting design scored {a0:.4f} K):\n" + "\n".join(lines)
            + "\n\nHot, still-unshaded candidate spots this round:\n" + "\n".join(hl)
            + "\n\nHistory of simulated moves (most recent last):\n" + ("\n".join(hist) if hist else "(none yet)")
            + "\n\nMenu:\n" + "\n".join(ml)
            + f"\n\nPick exactly {B} different menu numbers that you expect to give the largest TRUE cooling gain. "
              "Use the history to judge which kinds of moves actually help at this site. Diversify a little so one bad "
              f'guess does not waste the round. Answer with JSON only, as the last line: {{"picks": [n1, n2, ...]}} ({B} numbers)')
    est_prompt = int((len(sys_msg) + len(user)) / 3.0) + 200
    max_tok = max(1500, CTX - est_prompt - 512) if think else 1200
    body = {"model": "qwen3-32b", "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": user}],
            "temperature": 0.6, "top_p": 0.95, "max_tokens": max_tok, "seed": seed,
            "chat_template_kwargs": {"enable_thinking": bool(think)}}
    t0 = time.time()
    txt, reason, err, finish, usage, status = "", "", None, None, {}, "ok"
    for k in range(3):
        try:
            resp = _chat(body)
            msg = resp["choices"][0]["message"]
            finish = resp["choices"][0].get("finish_reason")
            txt, reason = msg.get("content") or "", msg.get("reasoning_content") or ""
            usage, err = resp.get("usage", {}), None
            break
        except Exception as e:  # noqa: BLE001
            err = repr(e)[:300]
            time.sleep(30)
    picks = parse_picks(txt, len(menu))
    if err:
        status = "error"
    elif finish == "length":
        status = "length"
    elif len(picks) < min(B, len(menu)):
        status = "noparse" if not picks else "short"
    followup = None
    if status != "ok" and not err:
        # ask once more: no thinking, JSON only, based on the earlier reasoning (tail)
        prev = (reason[-6000:] + "\n" + txt[-2000:]).strip()
        fb = {"model": "qwen3-32b", "temperature": 0.6, "top_p": 0.95, "max_tokens": 600, "seed": seed + 1,
              "chat_template_kwargs": {"enable_thinking": False},
              "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": user},
                           {"role": "assistant", "content": prev or "(no answer)"},
                           {"role": "user", "content": f"Output only the JSON line now: {{\"picks\": [...]}} with {B} different valid menu numbers."}]}
        try:
            r2 = _chat(fb)
            t2 = r2["choices"][0]["message"].get("content") or ""
            more = [v for v in parse_picks(t2, len(menu)) if v not in picks]
            picks = picks + more
            followup = {"content": t2[-1000:], "added": len(more)}
        except Exception as e:  # noqa: BLE001
            followup = {"err": repr(e)[:200]}
    log.write(json.dumps({"round": rd, "think": think, "sec": time.time() - t0, "usage": usage, "finish": finish, "status": status,
                          "err": err, "n_menu": len(menu), "max_tokens": max_tok, "seed": seed, "content": txt,
                          "reasoning_chars": len(reason), "reasoning_tail": reason[-4000:], "picks": picks,
                          "followup": followup, "prompt_chars": len(user)}) + "\n")
    log.flush()
    return picks[:B], time.time() - t0, usage, status


def run_arm(p, pool, arm, start, a0, rng, log, R, seed0):
    cur, cv = [list(q) for q in start], a0
    tr, ev, rounds = [cv], [0], []
    history, tried = [], {key(cur)}
    for rd in range(ROUNDS):
        menu, hots, contrib = build_menu(p, cur, tried)
        if not menu:
            tr.append(cv); ev.append(ev[-1]); rounds.append({"menu": 0})
            continue
        order = rng.permutation(len(menu))
        menu = [menu[k] for k in order]
        sec, usage, status = 0.0, {}, "n/a"
        if arm == "menu_random":
            picks = list(range(min(B, len(menu))))           # menu already shuffled: the first B are a random draw
        elif arm == "rule":
            picks = list(np.argsort([-m["dcheap"] for m in menu], kind="stable")[:B])
        elif arm == "rule_hist":
            picks = rule_hist_pick(menu, history)
        else:
            picks, sec, usage, status = llm_pick(menu, hots, contrib, cur, cv, a0, history, arm == "llm_think", log,
                                                 float(p.pix), seed0 + rd, rd)
        picks = [int(k) for k in picks]
        own = set(picks)
        nfill = 0
        if len(picks) < min(B, len(menu)):
            rest = [int(k) for k in rng.permutation(len(menu)) if int(k) not in own]
            nfill = min(B, len(menu)) - len(picks)
            picks = picks + rest[:nfill]
        props = [menu[k]["design"] for k in picks]
        vals = pool.map(_eval, props, chunksize=1)
        R["n_evals"] += len(props)
        j = int(np.argmax(vals))
        acc = vals[j] > cv
        for n, (k, v) in enumerate(zip(picks, vals)):
            m = menu[k]
            tried.add(key(m["design"]))
            history.append({"round": rd, "act": m["act"], "from": cv, "val": v, "acc": bool(acc and n == j), "dcheap": m["dcheap"],
                            "kind": m["kind"], "step": m["step"], "tree": m["tree"], "filled": k not in own,
                            "feats": feats(m), "menu_rank_cheap": int(sum(mm["dcheap"] > m["dcheap"] for mm in menu))})
        if acc:
            cur, cv = props[j], vals[j]
        tr.append(cv); ev.append(ev[-1] + len(props))
        dq = np.percentile([m["dcheap"] for m in menu], [0, 25, 50, 75, 100]).tolist()
        rounds.append({"menu": len(menu), "fill": nfill, "best_filled": bool(picks[j] not in own), "llm_sec": sec,
                       "llm_tokens": usage.get("completion_tokens"), "prompt_tokens": usage.get("prompt_tokens"),
                       "status": status, "dcheap_q": dq})
    return {"trace": tr, "evals": ev, "pos": cur, "rounds": rounds,
            "history": [{k: v for k, v in h.items() if k != "feats"} for h in history]}


def main(site, tree, nproc, arms):
    here = Path(__file__).resolve().parent
    outd, logd = here / "e5_out", here / "e5_log"
    outd.mkdir(exist_ok=True); logd.mkdir(exist_ok=True)
    fout = outd / f"{site}__{tree}.json"
    lock = outd / f"{site}__{tree}.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{socket.gethostname()} {os.getpid()} {time.time():.0f}".encode()); os.close(fd)
    except FileExistsError:
        print("skip locked", site, tree, flush=True)
        return
    old = {}
    if fout.exists():
        try:
            old = json.loads(fout.read_text(encoding="utf-8"))
        except ValueError:
            old = {}
    t0 = time.time()
    R = {"site": site, "tree": tree, "rounds": ROUNDS, "B": B, "n_hot": N_HOT, "code": CODE_HASH, "n_evals": 0, "arms": {}}
    if old.get("rounds") == ROUNDS and old.get("B") == B and old.get("code") == CODE_HASH:
        R["arms"] = old.get("arms", {})

    def save():
        R["minutes"] = (time.time() - t0) / 60
        tmpf = fout.with_suffix(f".{socket.gethostname()}.{os.getpid()}.tmp")
        tmpf.write_text(json.dumps(R), encoding="utf-8"); tmpf.replace(fout)

    try:
        p = L.load_problem(site, tree)
        ref, pol, gref = load_designs(site, tree)
        R["greedy_A_ref"] = gref
        e4f = Path(__file__).resolve().parents[1] / "e123/e4_out" / f"{site}__{tree}.json"
        with mp.get_context("spawn").Pool(nproc, initializer=_init, initargs=(site, tree)) as pool, \
                open(logd / f"{site}__{tree}.jsonl", "a", encoding="utf-8") as log:
            a_ref, a_pol = pool.map(_eval, [ref, pol], chunksize=1)
            R["ref0"], R["policy0"] = a_ref, a_pol
            if e4f.exists():
                e4 = json.loads(e4f.read_text(encoding="utf-8"))["V0"]
                R["e4_start_dev"] = max(abs(a_ref - e4["ref0"]) / e4["ref0"], abs(a_pol - e4["policy0"]) / e4["policy0"])
            for arm in arms:
                for sname, start, a0 in (("ref", ref, a_ref), ("policy", pol, a_pol)):
                    k = f"{arm}|{sname}"
                    if k in R["arms"]:
                        continue
                    seed0 = zlib.crc32(f"e5|{site}|{tree}|{k}".encode())
                    rng = np.random.default_rng(seed0)
                    log.write(json.dumps({"arm": arm, "start": sname, "code": CODE_HASH}) + "\n")
                    R["arms"][k] = run_arm(p, pool, arm, start, a0, rng, log, R, seed0 % 1_000_000)
                    save()
        R["done_arms"] = sorted(R["arms"])
        save()
    except Exception:
        R["error"] = traceback.format_exc()[-1500:]
        save()
        raise
    finally:
        lock.unlink(missing_ok=True)
    print("done", site, tree, json.dumps({k: round(v["trace"][-1] / R["ref0"], 4) for k, v in R["arms"].items()}), flush=True)


if __name__ == "__main__":
    arms = sys.argv[4].split(",") if len(sys.argv) > 4 else ARMS_ALL
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), arms)
    os._exit(0)
