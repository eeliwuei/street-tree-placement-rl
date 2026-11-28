# -*- coding: utf-8 -*-
"""Learn the out-of-shadow cooling: train a fully convolutional network on the per-tree physics labels of
multisite/gen_out_labels.py. Input: site rasters + climate/tree vector; output: for every cell, the in-shadow and
out-of-shadow cooling of planting one tree there (two maps).
Training uses only role = train sites; on role = test (unseen cities) it is compared with the formula:
  - within a condition, correlation of predicted out-of-shadow cooling with the physics labels
    (formula: its spill term marginal_spill)
  - within a condition, correlation of predicted total cooling with the labels (formula: f0 + spill)
  - picking the top quarter of trees by predicted total cooling, how much their true cooling exceeds the mean
Units: label = per-tree cooling sum / number of ground cells / greedy cool_A x 10 (an average greedy tree ~ 1).
Usage: python fit_out_model.py --exported exported_fix2 --labels ../multisite/runs_fix2 --registry registry_all_v3.json --out runs/out_model
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import train_policy as tp

BASE_TRAIN, BASE_TEST = ["jarntorget", "kronhuset", "bilbao_w1", "bilbao_w2"], ["athens"]


class OutNet(nn.Module):
    def __init__(self, cin, C=48, dil=(1, 2, 4, 8, 16, 1, 2, 4, 8, 1)):
        super().__init__()
        self.emb = nn.Sequential(nn.Linear(6, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.stem = nn.Conv2d(cin, C, 3, padding=1)
        self.convs = nn.ModuleList(nn.Conv2d(C, C, 3, padding=d, dilation=d) for d in dil)
        self.norms = nn.ModuleList(nn.GroupNorm(8, C) for _ in dil)
        self.films = nn.ModuleList(nn.Linear(64, 2 * C) for _ in dil)
        self.head = nn.Conv2d(C, 2, 1)
        self.scale = nn.Linear(64, 2)                       # climate-dependent overall scale (one for in-shadow, one for out-of-shadow)

    def forward(self, x, vec):
        e = self.emb(vec)
        h = F.relu(self.stem(x))
        for conv, norm, film in zip(self.convs, self.norms, self.films):
            g, b = film(e).chunk(2, 1)
            h = h + F.relu(norm(conv(h)) * (1 + g[:, :, None, None]) + b[:, :, None, None])
        return F.softplus(self.head(h)) * torch.exp(self.scale(e))[:, :, None, None]


def load_config(f, labs, dev):
    s = tp.Site(f, dev)
    z = torch.zeros(1, s.nt, s.h, s.w, device=dev)
    M0 = s.marginal(z)[0]
    S0 = s.marginal_spill(z)[0]
    x = torch.cat([s.static, (M0 / s.m0)[None], (S0 / s.m0)[None], s.ground[None]], 0)
    rows = []
    for src, lab in enumerate(labs):                      # src 0 = random/hottest positions, 1 = positions with the highest formula score
        for d in (lab["designs"] if lab else []):
            for r in d["trees"]:
                y, xx = r["y"] - s.r0, r["x"] - s.c0
                if 0 <= y < s.h and 0 <= xx < s.w:
                    k = 10.0 / lab["n_A"] / s.greedy_A
                    rows.append([y, xx, r["cool_in"] * k, r["cool_out"] * k, src])
    rows = np.array(rows, np.float32)
    yx = rows[:, :2].astype(np.int64)
    sc = 10.0 / s.greedy_obj
    form = np.stack([M0[yx[:, 0], yx[:, 1]].cpu().numpy() * sc, S0[yx[:, 0], yx[:, 1]].cpu().numpy() * sc], 1)
    return dict(x=x.half().cpu(), vec=s.vec.cpu(), yx=torch.as_tensor(yx), y=torch.as_tensor(rows[:, 2:4]), src=rows[:, 4], form=form,
                site=s.site, tree=s.tree)


def report(tag, data, pred, src=None):
    """If src is given, only labels of that position type are used."""
    if src is not None:
        keep = [d["src"] == src for d in data]
        data = [dict(d, y=d["y"][torch.as_tensor(k)], form=d["form"][k]) for d, k in zip(data, keep)]
        pred = [p[k] for p, k in zip(pred, keep)]
    out = {}
    for tree in ("small", "large"):
        c_out, c_out_f, c_tot, c_tot_f, up, up_f, orc = [], [], [], [], [], [], []
        for d, p in zip(data, pred):
            if d["tree"] != tree or len(p) < 8:
                continue
            y = d["y"].numpy()
            tot = y.sum(1)
            cc = lambda a_, b_: np.corrcoef(a_, b_)[0, 1] if a_.std() > 1e-9 and b_.std() > 1e-9 else np.nan
            c_out.append(cc(p[:, 1], y[:, 1])); c_out_f.append(cc(d["form"][:, 1], y[:, 1]))
            c_tot.append(cc(p.sum(1), tot)); c_tot_f.append(cc(d["form"].sum(1), tot))
            q = max(1, len(tot) // 4)
            up.append(tot[np.argsort(-p.sum(1))[:q]].mean() / tot.mean()); up_f.append(tot[np.argsort(-d["form"].sum(1))[:q]].mean() / tot.mean())
            orc.append(np.sort(tot)[-q:].mean() / tot.mean())
        if not c_out:
            continue
        m = lambda v: float(np.nanmean(v))
        out[tree] = dict(n=len(c_out), corr_out_model=m(c_out), corr_out_formula=m(c_out_f), corr_total_model=m(c_tot), corr_total_formula=m(c_tot_f),
                         top_quarter_model=m(up), top_quarter_formula=m(up_f), top_quarter_oracle=m(orc))
        print(f"[{tag} {tree}] configs {len(c_out)}  out-of-shadow corr model {m(c_out):+.3f} formula {m(c_out_f):+.3f} | total corr model {m(c_tot):+.3f} formula {m(c_tot_f):+.3f}"
              f" | top quarter model x{m(up):.3f} formula x{m(up_f):.3f} oracle x{m(orc):.3f}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exported", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--registry", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-configs", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device(a.device)
    tp.Site.USE_SPILL2 = True
    a.out.mkdir(parents=True, exist_ok=True)
    reg = json.loads(a.registry.read_text(encoding="utf-8"))
    role = {k: v.get("role") for k, v in reg.items()}
    role.update({s: "train" for s in BASE_TRAIN}); role.update({s: "test" for s in BASE_TEST})
    files = sorted(a.labels.glob("*/*_n1/out_labels.json"))
    if a.max_configs:
        files = files[:: max(1, len(files) // a.max_configs)][: a.max_configs]
    train, test = [], []
    for i, lf in enumerate(files):
        lab = json.loads(lf.read_text(encoding="utf-8"))
        ef = a.exported / f"{lab['site']}__{lab['tree']}.npz"
        if not ef.exists() or role.get(lab["site"]) not in ("train", "test") or not lab["designs"]:
            continue
        tf = lf.with_name("out_labels_top.json")
        with torch.no_grad():
            d = load_config(ef, [lab, json.loads(tf.read_text(encoding="utf-8")) if tf.exists() else None], dev)
        (train if role[lab["site"]] == "train" else test).append(d)
        if i % 100 == 0:
            print(f"loaded {i}/{len(files)}", flush=True)
    print(f"train configs {len(train)}  test configs {len(test)}  labels {sum(len(d['y']) for d in train)} / {sum(len(d['y']) for d in test)}", flush=True)
    net = OutNet(train[0]["x"].shape[0]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-4)
    steps = a.epochs * len(train)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps // 8 + 2)

    def predict(data):
        net.eval()
        out = []
        with torch.no_grad():
            for d in data:
                p = net(d["x"].to(dev).float()[None], d["vec"].to(dev)[None])[0]
                out.append(p[:, d["yx"][:, 0].to(dev), d["yx"][:, 1].to(dev)].T.cpu().numpy())
        net.train()
        return out

    res = {}
    k = 0
    for ep in range(a.epochs):
        tot = 0.0
        for i in np.random.permutation(len(train)):
            d = train[i]
            x = d["x"].to(dev).float()
            # no flip augmentation: the sun direction is fixed and flipping would break the shadow geometry
            p = net(x[None], d["vec"].to(dev)[None])[0]
            pp = p[:, d["yx"][:, 0].to(dev), d["yx"][:, 1].to(dev)].T
            loss = F.smooth_l1_loss(pp, d["y"].to(dev), beta=0.2)
            (loss / 8).backward()
            tot += float(loss)
            k += 1
            if k % 8 == 0:
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step(); opt.zero_grad(); sched.step()
        print(f"epoch {ep} train loss {tot / len(train):.4f}", flush=True)
        if ep % 5 == 4 or ep == a.epochs - 1:
            pt = predict(test)
            res[ep] = dict(test=report(f"ep{ep} test", test, pt), test_random=report(f"ep{ep} test random positions", test, pt, 0),
                           test_top=report(f"ep{ep} test top-formula positions", test, pt, 1))
    res["train_final"] = report("final train", train, predict(train))
    torch.save(net.state_dict(), a.out / "out_model.pt")
    (a.out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
