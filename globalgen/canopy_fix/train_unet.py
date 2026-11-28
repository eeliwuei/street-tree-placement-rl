# -*- coding: utf-8 -*-
"""Step 3: train the canopy correction network (U-Net, ImageNet-pretrained ResNet-34 encoder, multi-task).

Input: features.CHANNELS (Meta CHM v1/v2, buildings, water, WorldCover, Sentinel-2 10 bands + indices), 1 m.
Output heads:
  0 canopy presence (logit; truth = LiDAR vegetation >= 2 m, same as the site rule)
  1 canopy height (loss only on truth canopy cells)
  2 LiDAR structures (carports, shade roofs, small buildings outside footprints; logit; truth only in point-cloud cities)
  3 low vegetation (< 4 m within canopy; logit)
Loss: presence = weighted BCE (positive weight from the training share, extra weight on 2-4 m low vegetation) + soft
Dice; height = L1 in log space; structure = weighted BCE.
Random 320 x 320 crops sampled uniformly over cities (flip and 90-degree rotation augmentation). Every 500 steps the
model is evaluated on the whole validation cities, the threshold is swept on them, and the best checkpoint is chosen
by mean validation canopy IoU. Test cities (whole cities held out) are never used.

    "${TREE_RL_PY_CANOPY:-python3}" -I globalgen/canopy_fix/train_unet.py --name unet_r34 --gpu 0
Weights: official torchvision ImageNet weights (download.pytorch.org); the first convolution is expanded to the number
of channels (mean of the RGB weights, copied).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cf_common as C  # noqa: E402
import evalcore as E  # noqa: E402
import features as F  # noqa: E402

THRESHOLDS = np.round(np.arange(0.2, 0.81, 0.05), 2)


def load_city(city, in_ram=False):
    X = np.load(C.DATA / f"{city}_X.npy", mmap_mode=None if in_ram else "r")
    z = np.load(C.DATA / f"{city}_Y.npz")
    return X, {k: z[k] for k in z.files}


def norm_stats(cities, n=200000, seed=0):
    rng = np.random.default_rng(seed)
    acc = []
    for c in cities:
        X, Y = load_city(c)
        ok = np.argwhere(Y["can"] != 255)
        pick = ok[rng.choice(len(ok), min(n // len(cities), len(ok)), replace=False)]
        acc.append(np.asarray(X[:, pick[:, 0], pick[:, 1]], dtype=np.float32))
    A = np.concatenate(acc, axis=1)
    mu, sd = A.mean(axis=1), A.std(axis=1)
    sd[sd < 1e-3] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


NOUT = 4      # 0 canopy presence logit, 1 log height, 2 structure logit, 3 low vegetation (< 4 m within canopy) logit


def make_model(in_ch, arch="unet", encoder="resnet34", pretrained=True, nout=NOUT):
    import segmentation_models_pytorch as smp
    import torch
    if arch == "unet":
        m = smp.Unet(encoder, encoder_weights=None, in_channels=3, classes=nout, decoder_attention_type="scse")
    else:
        m = smp.UnetPlusPlus(encoder, encoder_weights=None, in_channels=3, classes=nout)
    if pretrained:
        import torchvision
        tv = {"resnet34": torchvision.models.ResNet34_Weights.IMAGENET1K_V1,
              "resnet50": torchvision.models.ResNet50_Weights.IMAGENET1K_V2}[encoder]
        sd = tv.get_state_dict(progress=False)
        sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
        m.encoder.load_state_dict(sd)                     # the smp encoder = torchvision ResNet without fc, same key names; strict match
    w = m.encoder.conv1.weight.data                       # [64, 3, 7, 7]
    new = torch.nn.Conv2d(in_ch, w.shape[0], kernel_size=7, stride=2, padding=3, bias=False)
    new.weight.data = w.mean(dim=1, keepdim=True).repeat(1, in_ch, 1, 1) * (3.0 / in_ch)
    m.encoder.conv1 = new
    return m


class Crops:
    """Random crops sampled uniformly over cities."""

    def __init__(self, cities, mu, sd, size=320, seed=42, aug=False):
        self.data = [load_city(c, in_ram=True) for c in cities]   # all training cities in memory (about 0.25 GB per city)
        self.cities = cities
        self.mu, self.sd = mu[:, None, None], sd[:, None, None]
        self.size = size
        self.rng = np.random.default_rng(seed)
        self.aug = aug
        names = F.CHANNELS
        self.s2_idx = [i for i, n in enumerate(names) if n.startswith("s2_")]
        self.h_idx = [i for i, n in enumerate(names) if n in ("chm_v2", "chm_v1", "chm_v2_max5", "chm_v2_mean9")]
        self.v1_idx = [names.index("chm_v1")]

    def one(self):
        r = self.rng
        for _ in range(50):
            X, Y = self.data[r.integers(len(self.data))]
            H, W = Y["can"].shape
            y0, x0 = r.integers(0, H - self.size + 1), r.integers(0, W - self.size + 1)
            sl = (slice(y0, y0 + self.size), slice(x0, x0 + self.size))
            can = Y["can"][sl]
            if (can != 255).mean() >= 0.5:
                break
        x = np.asarray(X[(slice(None),) + sl], dtype=np.float32)
        if self.aug:
            # Radiometric differences and Meta height bias between cities are the main obstacle to cross-city
            # generalisation: each crop gets a random S2 per-band gain x U(0.85, 1.15) + offset N(0, 0.05) (feature
            # unit = reflectance x 5), Meta v1/v2 heights x U(0.75, 1.3), and with 10 % probability the whole S2 or
            # Meta v1 group is dropped (set to the training mean), so the network does not rely on one source.
            si = self.s2_idx
            x[si] = x[si] * r.uniform(0.85, 1.15, (len(si), 1, 1)) + r.normal(0, 0.05, (len(si), 1, 1))
            g = r.uniform(0.75, 1.3)
            x[self.h_idx] *= g
            if r.random() < 0.1:
                x[si] = self.mu[si]
            if r.random() < 0.1:
                x[self.v1_idx] = self.mu[self.v1_idx]
        x = (x - self.mu) / self.sd
        h = Y["h"][sl].astype(np.float32)
        st = Y["struct"][sl]
        k = r.integers(4)
        x, can, h, st = (np.rot90(a, k, axes=(-2, -1)) for a in (x, can, h, st))
        if r.random() < 0.5:
            x, can, h, st = (a[..., ::-1] for a in (x, can, h, st))
        return [np.ascontiguousarray(a) for a in (x, can, h, st)]

    def batch(self, n):
        items = [self.one() for _ in range(n)]
        return [np.stack(a) for a in zip(*items)]


def predict_window(model, X, mu, sd, dev, tile=512, overlap=96):
    """Full-window sliding inference (overlaps blended with cosine weights). X: [C,H,W] float16. Returns prob, height, struct_prob."""
    import torch
    Cn, H, W = X.shape
    P = None
    Wt = np.zeros((H, W), np.float32)
    step = tile - overlap
    win = np.outer(np.hanning(tile + 2)[1:-1], np.hanning(tile + 2)[1:-1]).astype(np.float32) + 1e-3
    ys = list(range(0, max(H - tile, 0) + 1, step))
    xs = list(range(0, max(W - tile, 0) + 1, step))
    if ys[-1] + tile < H:
        ys.append(H - tile)
    if xs[-1] + tile < W:
        xs.append(W - tile)
    pad_h, pad_w = max(tile - H, 0), max(tile - W, 0)
    Xn = (np.asarray(X, np.float32) - mu[:, None, None]) / sd[:, None, None]
    if pad_h or pad_w:
        Xn = np.pad(Xn, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for y in ys:
            for x in xs:
                inp = torch.from_numpy(Xn[:, y:y + tile, x:x + tile][None]).to(dev)
                out = 0
                for k in range(4):                     # test-time augmentation over 4 rotations
                    o = model(torch.rot90(inp, k, dims=(2, 3)))
                    out = out + torch.rot90(o.float(), -k, dims=(2, 3))
                o = (out / 4)[0].float().cpu().numpy()
                if P is None:
                    P = np.zeros((o.shape[0], H, W), np.float32)
                hh, ww = min(tile, H - y), min(tile, W - x)
                P[:, y:y + hh, x:x + ww] += o[:, :hh, :ww] * win[:hh, :ww]
                Wt[y:y + hh, x:x + ww] += win[:hh, :ww]
    P /= Wt
    prob = 1 / (1 + np.exp(-P[0]))
    sprob = 1 / (1 + np.exp(-P[2]))
    if P.shape[0] >= 4:                                   # v2: log height + low-vegetation head
        height = np.exp(np.clip(P[1], 0, 4))
        low = 1 / (1 + np.exp(-P[3]))
        # cells the low-vegetation head calls < 4 m: height clipped to 2-3.9 m; otherwise >= 4 m
        height = np.where(low >= 0.5, np.clip(height, 2.0, 3.9), np.maximum(height, 4.0))
    else:                                                 # v1: softplus height
        height = np.log1p(np.exp(np.clip(P[1], -20, 20))) + 0.5
    return prob, height.astype(np.float32), sprob


def window_aux(city):
    """Generator building and water masks used in evaluation (from inputs.npz)."""
    g = C.window_grid(city)
    z = np.load(C.WORK / C.wkey(city, g) / "inputs.npz", allow_pickle=False)
    return z["bld"].astype(bool), z["water"].astype(bool)


def eval_cities(model, cities, mu, sd, dev, thresholds=THRESHOLDS):
    res = {}
    for c in cities:
        X, Y = load_city(c)
        prob, height, _ = predict_window(model, X, mu, sd, dev)
        bld, water = window_aux(c)
        valid = Y["can"] != 255
        tc = np.where(Y["can"] == 1, Y["h"].astype(np.float32), 0)
        res[c] = {}
        for t in thresholds:
            pc = E.compose_canopy(prob >= t, height, bld, water)
            m = E.metrics(pc, tc, valid)
            res[c][float(t)] = dict(iou=m["iou"], h_mae=m["h_mae"], low_recall_low=m["low_recall_low"],
                                    map_mae=m["map_mae"])
    return res


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="unet_r34")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--iters", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--arch", default="unet")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--low-weight", type=float, default=3.0, help="BCE weight of truth 2-4 m low vegetation")
    ap.add_argument("--w-h", type=float, default=0.1, help="height loss weight (log-height L1 x 10)")
    ap.add_argument("--ema", type=float, default=0.998)
    ap.add_argument("--aug", action="store_true", help="cross-city radiometric / height perturbation + source dropout")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train-cities", nargs="*", help="default = cities with split=train in index.json")
    ap.add_argument("--val-cities", nargs="*", help="default = split=val")
    a = ap.parse_args()
    os.environ.setdefault("TORCH_HOME", str(C.DL / "weights"))
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device(f"cuda:{a.gpu}")
    idx = json.loads((C.DATA / "index.json").read_text(encoding="utf-8"))
    tr = a.train_cities or sorted(c for c, v in idx.items() if v["split"] == "train")
    va = a.val_cities or sorted(c for c, v in idx.items() if v["split"] == "val")
    out = C.RUNS / a.name
    out.mkdir(parents=True, exist_ok=True)
    mu, sd = norm_stats(tr)
    np.savez(out / "norm.npz", mu=mu, sd=sd, channels=np.array(F.CHANNELS))
    # positive share
    pos = np.mean([idx[c]["canopy_frac"] for c in tr])
    pw = float(min((1 - pos) / max(pos, 1e-3), 6.0))
    cfg = dict(vars(a), train=tr, val=va, pos_frac=pos, pos_weight=pw, channels=F.CHANNELS, nout=NOUT)
    (out / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    print("train", tr, "\nval", va, f"\npos {pos:.3f} pos_weight {pw:.2f}", flush=True)
    model = make_model(len(F.CHANNELS), a.arch, a.encoder, not a.no_pretrained).to(dev)
    import copy
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1.0, (i + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(i, a.iters) / a.iters)))
    data = Crops(tr, mu, sd, a.size, a.seed, aug=a.aug)
    best, hist = -1.0, []
    t0 = time.time()
    for it in range(1, a.iters + 1):
        model.train()
        x, can, h, st = data.batch(a.batch)
        x = torch.from_numpy(x).to(dev, non_blocking=True)
        can = torch.from_numpy(can.astype(np.int64)).to(dev)
        h = torch.from_numpy(h).to(dev)
        st = torch.from_numpy(st.astype(np.int64)).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(x)
        o = o.float()
        valid = can != 255
        y = (can == 1).float()
        w = torch.where(y > 0, torch.full_like(y, pw), torch.ones_like(y))
        w = torch.where((y > 0) & (h < 4.0), w * a.low_weight, w) * valid.float()
        bce = torch.nn.functional.binary_cross_entropy_with_logits(o[:, 0], y, weight=w, reduction="sum") / w.sum().clamp(min=1)
        p = torch.sigmoid(o[:, 0]) * valid.float()
        dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + (y * valid.float()).sum() + 1)
        hm = (y > 0) & valid
        # height: L1 in log space (relative error, so low vegetation is not dominated by tall trees); low-vegetation
        # head: BCE on canopy cells (< 4 m positive)
        lh = torch.nn.functional.l1_loss(o[:, 1][hm], torch.log(h[hm].clamp(min=1.0))) * 10 if hm.any() else o.sum() * 0
        if hm.any():
            yl = (h[hm] < 4.0).float()
            pl = float(min(max((1 - yl.mean().item()) / max(yl.mean().item(), 1e-3), 1.0), 8.0))
            ll = torch.nn.functional.binary_cross_entropy_with_logits(
                o[:, 3][hm], yl, pos_weight=torch.tensor(pl, device=dev))
        else:
            ll = o.sum() * 0
        sv = st != 255
        if sv.any():
            ys_ = (st == 1).float()
            ws = torch.where(ys_ > 0, torch.full_like(ys_, 5.0), torch.ones_like(ys_)) * sv.float()
            ls = torch.nn.functional.binary_cross_entropy_with_logits(o[:, 2], ys_, weight=ws, reduction="sum") / ws.sum()
        else:
            ls = o.sum() * 0
        loss = bce + dice + a.w_h * lh + 0.5 * ls + 0.5 * ll
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        with torch.no_grad():                                 # exponential moving average of the weights (the EMA model is evaluated and saved; more stable)
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(a.ema).add_(pm.detach(), alpha=1 - a.ema)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)
        if it % 100 == 0:
            print(f"it {it} loss {loss.item():.4f} bce {bce.item():.4f} dice {dice.item():.4f} h {lh.item():.3f} "
                  f"s {ls.item():.4f} low {ll.item():.4f} {time.time() - t0:.0f}s", flush=True)
        if it % a.eval_every == 0 or it == a.iters:
            r = eval_cities(ema, va, mu, sd, dev)
            ious = {t: np.mean([r[c][t]["iou"] for c in va]) for t in r[va[0]]}
            tb = max(ious, key=ious.get)
            low = float(np.nanmean([r[c][tb]["low_recall_low"] for c in va]))
            score = ious[tb] + 0.25 * low          # checkpoint choice: canopy IoU + 0.25 x low-vegetation (< 4 m) recall (validation cities only)
            row = dict(it=it, best_t=tb, val_iou=ious[tb], val_low_recall_low=low, score=score,
                       per_city={c: r[c][tb] for c in va}, s=round(time.time() - t0))
            hist.append(row)
            print("[eval]", json.dumps(row), flush=True)
            if score > best:
                best = score
                torch.save(ema.state_dict(), out / "best.pt")
                (out / "best.json").write_text(json.dumps(dict(row, thresholds=r), indent=1), encoding="utf-8")
            (out / "history.json").write_text(json.dumps(hist, indent=1), encoding="utf-8")
    torch.save(ema.state_dict(), out / "last.pt")
    (out / "done.json").write_text(json.dumps(dict(best_val_score=best, seconds=round(time.time() - t0))), encoding="utf-8")


if __name__ == "__main__":
    main()
