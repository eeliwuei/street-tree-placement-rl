# -*- coding: utf-8 -*-
"""Tree-placement policy training (PPO / GRPO): place trees one at a time, score the final design with the full
physics model (SOLWEIG).

Environment
  - Each step picks one candidate cell for a tree (at least one crown diameter from placed trees); the episode
    ends after n trees.
  - Step reward = increase of the cheap objective (TreePlanter shade coverage) / cheap objective of the greedy design.
  - The last step adds "physics result / greedy physics result - sum of cheap rewards".
    So the return of a design = physics cooling / greedy physics cooling (1.0 = as good as greedy), with one
    physics evaluation per design.
Policy
  - Fully convolutional network with one score per cell; score = beta x cheap-objective marginal-gain map + a
    learned correction (initially 0). Training therefore starts close to greedy and learns the difference between
    the physics model and the cheap objective.
  - Condition vector (latitude, daily global radiation, max air temperature, solar altitude, tree height,
    crown diameter, progress) injected by FiLM.
Run in the training environment (torch); physics evaluation runs in subprocesses of the SOLWEIG environment:
    python train_policy.py --exported exported --out runs/p1 --phys-python "$TREE_RL_PY_SOLWEIG"
"""
import argparse
import json
import os
import queue
import subprocess
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------------------------
# Physics evaluation process pool (a fixed few processes per site, so no process loads every site into memory)
# ---------------------------------------------------------------------------------------------
class PhysPool:
    def __init__(self, py, sites, groups, per_group, threads, log_dir):
        """Sites are assigned in order to `groups` groups with `per_group` processes each; a process loads only its group's sites."""
        self.py, self.threads, self.log_dir = str(py), str(threads), Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.group = {s: i % groups for i, s in enumerate(sites)}
        self.q = {g: queue.Queue() for g in range(groups)}
        self.n_done, self.n_restart, self._id = 0, 0, 0
        self.lock = threading.Lock()
        for g in range(groups):
            for k in range(per_group):
                threading.Thread(target=self._loop, args=(g, k), daemon=True).start()

    def _spawn(self, name):
        env = dict(os.environ, RAYON_NUM_THREADS=self.threads, OMP_NUM_THREADS=self.threads,
                   OPENBLAS_NUM_THREADS=self.threads, MKL_NUM_THREADS=self.threads)
        err = open(self.log_dir / f"{name}.log", "a")
        return subprocess.Popen([self.py, str(HERE / "phys_worker.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=err, text=True, env=env)

    def _loop(self, site, k):
        name = f"g{site}_{k}"
        proc = self._spawn(name)
        while True:
            job, fut = self.q[site].get()
            res = None
            for _ in range(4):
                try:
                    proc.stdin.write(json.dumps(job) + "\n")
                    proc.stdin.flush()
                    line = proc.stdout.readline()
                    if line:
                        res = json.loads(line)
                        break
                except (BrokenPipeError, OSError):
                    pass
                with self.lock:                       # process died: restart and retry
                    self.n_restart += 1
                proc.kill()
                proc = self._spawn(name)
            with self.lock:
                self.n_done += 1
            fut.set_result(res if res is not None else {"error": "worker died 4 times"})

    def submit(self, site, tree, pos):
        with self.lock:
            self._id += 1
            i = self._id
        fut = Future()
        self.q[self.group[site]].put(({"id": i, "site": site, "tree": tree, "pos": pos}, fut))
        return fut


# ---------------------------------------------------------------------------------------------
# Site (read from the export_site.py npz) and the cheap objective on the GPU
# ---------------------------------------------------------------------------------------------
class Site:
    USE_SPILL2 = False                                 # set in main() from --spill2-prior
    USE_SPILL2_ALL = False                             # set in main() from --spill2-all (spill to all ground, no re-export needed)
    RICH_OBS = False                                   # set in main() from --rich-obs (adds ground mask, per-period weights/shade, placed-tree map)

    def __init__(self, f, dev):
        z = np.load(f)
        self.site, self.tree = Path(f).stem.split("__")
        t = lambda k: torch.as_tensor(z[k].astype(np.float32), device=dev)
        self.W, self.K = t("W"), t("K")
        self.nt, self.h, self.w = self.W.shape
        self.py0, self.py1, self.px0, self.px1 = (int(v) for v in z["pad"])
        self.r0, self.c0 = int(z["clip"][0]), int(z["clip"][2])
        self.cand = torch.as_tensor(z["cand"], device=dev)
        self.ground = torch.as_tensor(z["area_A"].astype(np.float32), device=dev) if "area_A" in z else self.cand.float()
        self.dia2 = float(z["dia"]) ** 2
        self.greedy_A, self.greedy_B, self.greedy_obj = float(z["greedy_A"]), float(z["greedy_B"]), float(z["greedy_obj"])
        self.greedy_pos = z["greedy_pos"].tolist()
        wsum = self.W.sum(0)
        wmax = wsum.max().clamp(min=1e-6)
        base_static = [(t("bh") / 20).clamp(0, 3), (t("cdsm") / 20).clamp(0, 2), t("tbase") / 10,
                       t("sunfrac"), self.cand.float(), wsum / wmax]
        if Site.RICH_OBS:
            t1, t2 = max(1, self.nt // 3), max(2, (2 * self.nt) // 3)
            base_static += [self.ground, self.W[:t1].sum(0) / wmax, self.W[t1:t2].sum(0) / wmax, self.W[t2:].sum(0) / wmax]
        self.static = torch.stack(base_static)
        lat, ghi, tamax, alt = (float(v) for v in z["climate"])
        self.vec = torch.tensor([lat / 60, ghi / 8000, tamax / 35, alt / 90, float(z["height"]) / 12, float(z["dia"]) / 7],
                                device=dev)
        self.Y = torch.arange(self.h, device=dev)[None, :, None]
        self.X = torch.arange(self.w, device=dev)[None, None, :]
        self.m0 = float(self.marginal(torch.zeros(1, self.nt, self.h, self.w, device=dev))[0][self.cand].max())
        pf = Path(f).parent / "spill" / (Path(f).stem + ".npy")        # shadow-spill weights (export_spill.py); 0 if missing
        self.Wv = self.W * torch.as_tensor(np.load(pf).astype(np.float32), device=dev)[None] if pf.exists() else None
        self.S2 = None
        self.use_spill2_all = False
        if Site.USE_SPILL2_ALL:
            # spill to all ground (exp_spill2.py --form all, ell=6 m, rho=0.5), computed directly from W, K, area_A, greedy_pos of the export
            R, ell, rho = 40, 6.0, 0.5
            yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
            rr = np.hypot(yy, xx)
            G = np.exp(-rr / ell)
            G[rr > R] = 0
            G /= G.sum()
            H2, W2 = self.h + 2 * R, self.w + 2 * R
            big = np.zeros((H2, W2), np.float32)
            big[:2 * R + 1, :2 * R + 1] = G
            big = np.roll(big, (-R, -R), (0, 1))
            self.Gf = torch.fft.rfft2(torch.as_tensor(big, device=dev))
            self.R2 = R
            self.Wp = self.W.clamp(min=0.0)
            # c = rho * f0(greedy) / fa_all(greedy) from greedy_pos
            ug = torch.zeros(1, self.nt, self.h, self.w, device=dev)
            for Yg, Xg in self.greedy_pos:
                yg, xg = int(Yg) - self.r0, int(Xg) - self.c0
                if 0 <= yg < self.h and 0 <= xg < self.w:
                    ag = torch.tensor([yg * self.w + xg], device=dev, dtype=torch.long)
                    ug = self.stamp(ug, ag)
            f0g = float((self.W[None] * ug).sum())
            m_ug = F.pad(ug * self.Wp[None], (R, R, R, R))
            cv_ug = torch.fft.irfft2(torch.fft.rfft2(m_ug) * self.Gf, s=m_ug.shape[-2:])[..., R:R + self.h, R:R + self.w]
            fag = float((self.ground[None, None] * (1 - ug) * cv_ug).sum())
            self.c_all = float(rho * f0g / fag) if fag > 1e-9 else 0.0
            self.use_spill2_all = True
        qf = Path(f).parent / "spill2" / (Path(f).stem + ".npz")       # additive shadow spill (export_spill2.py)
        if Site.USE_SPILL2 and not self.use_spill2_all and qf.exists():
            q = np.load(qf)
            self.S2 = torch.as_tensor(q["S"].astype(np.float32), device=dev)                       # sunlit ground (nt, h, w)
            self.cw = torch.as_tensor((float(q["c"]) * q["wbar"]).astype(np.float32), device=dev)[:, None, None]
            R = int(q["R"])
            yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
            rr = np.hypot(yy, xx)
            G = np.exp(-rr / float(q["ell"]))
            G[rr > R] = 0
            G /= G.sum()
            H2, W2 = self.h + 2 * R, self.w + 2 * R
            big = np.zeros((H2, W2), np.float32)
            big[:2 * R + 1, :2 * R + 1] = G
            big = np.roll(big, (-R, -R), (0, 1))                                                   # move the kernel centre to the origin
            self.Gf = torch.fft.rfft2(torch.as_tensor(big, device=dev))
            self.R2 = R
        sf = Path(f).parent / "sky" / (Path(f).stem + ".npy")          # sky-term map (export_sky.py); 0 if missing
        if sf.exists():
            g = torch.as_tensor(np.load(sf).astype(np.float32), device=dev)
            self.sky = g / g[self.cand].max().clamp(min=1e-6)
        else:
            self.sky = torch.zeros(self.h, self.w, device=dev)

    def marginal(self, u):
        """Cheap-objective gain of one more tree at each cell (pixel-times already shaded by new trees no longer count). u: (B, nt, h, w)"""
        x = F.pad(self.W[None] * (1 - u), (self.px0, self.px1, self.py0, self.py1))
        return F.conv2d(x, self.K[:, None], groups=self.nt).sum(1)

    def marginal_spill(self, u):
        """Like marginal, but each shaded pixel is weighted by how much open ground surrounds it (shadow-spill term).
        With USE_SPILL2_ALL: linearised marginal gain of "spill to all ground" (exp_spill2.py --form all);
        with USE_SPILL2: linearised marginal gain of "spill to sunlit ground"."""
        if self.use_spill2_all:
            R = self.R2
            m1 = F.pad(self.ground[None, None] * (1 - u), (R, R, R, R))
            cv1 = torch.fft.irfft2(torch.fft.rfft2(m1) * self.Gf, s=m1.shape[-2:])[..., R:R + self.h, R:R + self.w]
            m2 = F.pad(u * self.Wp[None], (R, R, R, R))
            cv2 = torch.fft.irfft2(torch.fft.rfft2(m2) * self.Gf, s=m2.shape[-2:])[..., R:R + self.h, R:R + self.w]
            x = F.pad((1 - u) * self.c_all * (self.Wp[None] * cv1 - self.ground[None, None] * cv2),
                      (self.px0, self.px1, self.py0, self.py1))
            return F.conv2d(x, self.K[:, None], groups=self.nt).sum(1)
        if self.S2 is not None:
            R = self.R2
            m = F.pad(self.S2[None] * (1 - 2 * u), (R, R, R, R))
            cv = torch.fft.irfft2(torch.fft.rfft2(m) * self.Gf, s=m.shape[-2:])[..., R:R + self.h, R:R + self.w]
            x = F.pad((1 - u) * self.cw[None] * self.S2[None] * cv, (self.px0, self.px1, self.py0, self.py1))
            return F.conv2d(x, self.K[:, None], groups=self.nt).sum(1)
        if self.Wv is None:
            return torch.zeros(u.shape[0], self.h, self.w, device=u.device)
        x = F.pad(self.Wv[None] * (1 - u), (self.px0, self.px1, self.py0, self.py1))
        return F.conv2d(x, self.K[:, None], groups=self.nt).sum(1)

    def attach_learned(self, onet, mode):
        """Learned prior (--learned-prior, model from fit_out_model.py): the model gives the in-shadow and out-of-shadow
        cooling (P_in, P_out) of planting one tree at each cell of the empty site. Once trees are placed it is
        discounted by r = M(u)/M(empty), the share of new shade the tree can still add. Extra channel in
        _build_obs = LA*r - LB*M/m0:
          mode = replace: prior = (P_in + P_out)*r / max over candidates (gamma=1 replaces the whole prior with the
                          model; gamma=0 falls back to the cheap-objective greedy)
          mode = out    : prior = M/m0 + kappa*P_out*r/m0, only the out-of-shadow term is replaced;
                          kappa = sum M0 / sum P_in (aligns model units to the cheap objective)"""
        assert self.S2 is not None and self.static.shape[0] == 6, "the learned prior needs spill2 files and cannot be combined with --rich-obs"
        z = torch.zeros(1, self.nt, self.h, self.w, device=self.W.device)
        M0 = self.marginal(z)[0]
        S0 = self.marginal_spill(z)[0]
        x = torch.cat([self.static, (M0 / self.m0)[None], (S0 / self.m0)[None], self.ground[None]], 0)
        p = onet(x[None], self.vec[None])[0].float()
        self.M0ok = M0 > 1e-6 * self.m0
        self.M0c = M0.clamp(min=1e-6 * self.m0)
        if mode == "replace":
            tot = p[0] + p[1]
            self.LA, self.LB = tot / tot[self.cand].max().clamp(min=1e-9), 1.0
        else:
            kappa = M0[self.cand].sum() / p[0][self.cand].sum().clamp(min=1e-9)
            self.LA, self.LB = kappa * p[1] / self.m0, 0.0
            if mode == "ratio":
                # keep the step-wise update of the formula spill term and only let the model correct its per-cell level:
                # extra channel = formula spill gain(u)/m0 x clip(model out-of-shadow / formula out-of-shadow (empty), 1/3, 3),
                # both first aligned by their totals over candidate cells
                k2 = S0[self.cand].clamp(min=0).sum() / (kappa * p[1])[self.cand].sum().clamp(min=1e-9)
                self.LR = torch.where(S0 > 1e-6 * self.m0, (k2 * kappa * p[1] / S0.clamp(min=1e-6 * self.m0)).clamp(1 / 3, 3), torch.ones_like(S0))
                self.LA = None

    def attach_cond(self, cnet, mode):
        """Conditional model as prior (--learned-mode cond / condout, model from fit_cond_model.py): after every tree
        the model re-predicts, given the trees placed so far, the in-shadow and out-of-shadow cooling of planting one
        more tree at each cell. Model units are 1/10 of the greedy design's physics cooling; multiplying by
        greedy_obj/(10*m0) converts them to the M/m0 units of the cheap objective. Extra channel in _build_obs:
          mode = cond    : (P_in + P_out)*g - M/m0 (gamma=1 replaces the whole prior with the model)
          mode = condout : P_out*g (in-shadow still from formula M, only the out-of-shadow term from the model)
        The next three first align the model's out-of-shadow term to the formula spill term by their totals over
        candidate cells on the empty site (factor k2); in-shadow always uses formula M:
          mode = condout2 : k2*P_out*g
          mode = condmix  : 0.5*formula spill(u)/m0 + 0.5*k2*P_out*g (average of formula and model)
          mode = condratio: formula spill(u)/m0 x clip(k2*P_out*g / (formula spill(u)/m0), 1/3, 3)
                            (the model corrects the formula only within a factor of 3)"""
        assert self.S2 is not None and self.static.shape[0] == 6, "the conditional-model prior needs spill2 files and cannot be combined with --rich-obs"
        z = torch.zeros(1, self.nt, self.h, self.w, device=self.W.device)
        self.M0n, self.S0n = self.marginal(z)[0] / self.m0, self.marginal_spill(z)[0] / self.m0
        self.CN, self.CMODE, self.CG = cnet, "condout", self.greedy_obj / (10.0 * self.m0)
        p0 = self.cond_extra(z, self.M0n[None] * self.m0, torch.zeros(1, self.h, self.w, device=z.device))[0]
        self.CK2 = float(self.S0n[self.cand].clamp(min=0).sum() / p0[self.cand].sum().clamp(min=1e-9))
        self.CMODE = mode

    def cond_extra(self, u, M, placed_map):
        B = u.shape[0]
        S = self.marginal_spill(u)
        idx = placed_map.flatten(1).nonzero()                # (design index, flat index) sorted by design
        dist = torch.full((B, self.h, self.w), 1e6, device=u.device)
        if idx.shape[0]:
            d = torch.sqrt(((self.Y - (idx[:, 1] // self.w)[:, None, None]) ** 2 + (self.X - (idx[:, 1] % self.w)[:, None, None]) ** 2).float())
            dist = dist.scatter_reduce(0, idx[:, 0][:, None, None].expand(-1, self.h, self.w), d, "amin")
        ex = lambda v: v[None, None].expand(B, -1, -1, -1)
        x = torch.cat([self.static[None].expand(B, -1, -1, -1), ex(self.ground), ex(self.M0n), ex(self.S0n), (M / self.m0)[:, None], (S / self.m0)[:, None],
                       u.mean(1)[:, None], placed_map[:, None], (dist.clamp(max=50) / 50)[:, None]], 1)
        p = self.CN(x, self.vec[None].expand(B, -1)).float()
        if self.CMODE == "cond":
            return (p[:, 0] + p[:, 1]) * self.CG - M / self.m0
        if self.CMODE == "condout":
            return p[:, 1] * self.CG
        po, Sn = self.CK2 * p[:, 1] * self.CG, S / self.m0
        if self.CMODE == "condout2":
            return po
        if self.CMODE == "condmix":
            return 0.5 * Sn + 0.5 * po
        return torch.where(Sn > 1e-6, Sn * (po / Sn.clamp(min=1e-6)).clamp(1 / 3, 3), Sn)

    def stamp(self, u, a):
        """Place a tree at flat index a and update the shade state."""
        one = torch.zeros(u.shape[0], 1, self.h * self.w, device=u.device)
        one[torch.arange(u.shape[0]), 0, a] = 1
        st = F.conv_transpose2d(one.view(-1, 1, self.h, self.w), self.K[None])
        return torch.maximum(u, st[:, :, self.py0:self.py0 + self.h, self.px0:self.px0 + self.w])

    def to_full(self, a):
        return [[int(v) // self.w + self.r0, int(v) % self.w + self.c0] for v in a]


N_STATIC, N_DYN, N_VEC = 6, 3, 7
DEAD_ENDS = [0]                                        # number of sampled designs that hit a dead end (see rollout)


class Net(nn.Module):
    def __init__(self, C=32, dil=(1, 2, 4, 8, 16, 1), beta=50.0, sky=False, gamma0=0.0, n_static=N_STATIC, n_dyn=N_DYN):
        super().__init__()
        self.n_static, self.n_dyn = n_static, n_dyn
        self.use_sky = bool(sky)                           # True / "sky" = sky-term map; "spill" = shadow-spill marginal gain
        self.extra_kind = "spill" if sky == "spill" else "sky"
        self.emb = nn.Sequential(nn.Linear(N_VEC, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.stem = nn.Conv2d(n_static + n_dyn + (1 if sky else 0), C, 3, padding=1)
        if sky:                                            # coefficient of the sky-term prior, initially 0 (initial policy still equals greedy)
            self.gamma = nn.Parameter(torch.tensor(float(gamma0)))
        self.convs = nn.ModuleList(nn.Conv2d(C, C, 3, padding=d, dilation=d) for d in dil)
        self.norms = nn.ModuleList(nn.GroupNorm(8, C) for _ in dil)
        self.films = nn.ModuleList(nn.Linear(64, 2 * C) for _ in dil)
        self.head = nn.Conv2d(C, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.log_beta = nn.Parameter(torch.tensor(float(np.log(beta))))
        self.value = nn.Sequential(nn.Linear(C + 64, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, obs, vec, free):
        e = self.emb(vec)
        h = F.relu(self.stem(obs))
        for k, (conv, norm, film) in enumerate(zip(self.convs, self.norms, self.films)):
            if k in getattr(self, "drop_blocks", ()):          # pruning experiment: skip the whole block
                continue
            g, b = film(e).chunk(2, dim=1)
            h = h + F.relu(norm(conv(h)) * (1 + g[:, :, None, None]) + b[:, :, None, None])
        logits = self.log_beta.exp() * obs[:, self.n_static] + self.head(h)[:, 0]
        if self.use_sky:
            logits = logits + self.gamma * self.log_beta.exp() * obs[:, self.n_static + self.n_dyn]
        fm = free[:, None].float()
        pooled = (h * fm).sum((2, 3)) / fm.sum((2, 3)).clamp(min=1)
        return logits, self.value(torch.cat([pooled, e], 1))[:, 0]


class FiLMBlock(nn.Module):
    """Residual block: two 3x3 convolutions; after the first, scale and shift by the condition vector (FiLM)."""

    def __init__(self, C, E=64):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(C, C, 3, padding=1), nn.Conv2d(C, C, 3, padding=1)
        self.n1, self.n2 = nn.GroupNorm(8, C), nn.GroupNorm(8, C)
        self.film = nn.Linear(E, 2 * C)

    def forward(self, h, e):
        g, b = self.film(e).chunk(2, dim=1)
        x = F.relu(self.n1(self.c1(h)) * (1 + g[:, :, None, None]) + b[:, :, None, None])
        return F.relu(h + self.n2(self.c2(x)))


class UNetAttn(nn.Module):
    """Larger architecture: U-Net with 4 downsamplings (skip connections) + global self-attention at the coarsest level.

    The small CNN sees only a few tens of metres; this one lets every position see the whole site at 1/16
    resolution (e.g. "the building to the south shades this spot in the afternoon") and returns to 1 m through
    the skip connections. Output as in Net: score = beta x marginal gain + learned correction (last layer of the
    correction initialised to 0, so the initial policy = greedy).
    """

    def __init__(self, C=48, beta=50.0, depth=4, heads=4, sky=False, gamma0=0.0, n_static=N_STATIC, n_dyn=N_DYN):
        super().__init__()
        self.n_static, self.n_dyn = n_static, n_dyn
        self.use_sky = bool(sky)
        self.extra_kind = "spill" if sky == "spill" else "sky"
        E = 64
        self.emb = nn.Sequential(nn.Linear(N_VEC, E), nn.ReLU(), nn.Linear(E, E), nn.ReLU())
        w = [C] + [min(C * 2 ** (i + 1), 4 * C) for i in range(depth)]      # e.g. 48, 96, 192, 192, 192
        self.stem = nn.Conv2d(n_static + n_dyn + (1 if sky else 0), C, 3, padding=1)
        if sky:
            self.gamma = nn.Parameter(torch.tensor(float(gamma0)))
        self.enc = nn.ModuleList(nn.ModuleList([FiLMBlock(w[i], E), FiLMBlock(w[i], E)]) for i in range(depth))
        self.down = nn.ModuleList(nn.Conv2d(w[i], w[i + 1], 3, stride=2, padding=1) for i in range(depth))
        self.mid1, self.mid2 = FiLMBlock(w[-1], E), FiLMBlock(w[-1], E)
        self.attn_norm = nn.GroupNorm(8, w[-1])
        self.attn = nn.MultiheadAttention(w[-1], heads, batch_first=True)
        self.fuse = nn.ModuleList(nn.Conv2d(w[i + 1] + w[i], w[i], 1) for i in range(depth))
        self.dec = nn.ModuleList(nn.ModuleList([FiLMBlock(w[i], E), FiLMBlock(w[i], E)]) for i in range(depth))
        self.head = nn.Conv2d(C, 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.log_beta = nn.Parameter(torch.tensor(float(np.log(beta))))
        self.value = nn.Sequential(nn.Linear(C + w[-1] + E, 128), nn.ReLU(), nn.Linear(128, 1))

    @staticmethod
    def _pos(h):
        """2-D sinusoidal positional encoding (attention itself is position-agnostic)."""
        B, C, H, W = h.shape
        q = C // 4
        f = torch.exp(torch.arange(q, device=h.device) * (-np.log(1000.0) / max(q - 1, 1)))
        y = torch.arange(H, device=h.device)[:, None] * f[None]
        x = torch.arange(W, device=h.device)[:, None] * f[None]
        pe = torch.zeros(C, H, W, device=h.device)
        pe[0:q] = y.sin().T[:, :, None]
        pe[q:2 * q] = y.cos().T[:, :, None]
        pe[2 * q:3 * q] = x.sin().T[:, None, :]
        pe[3 * q:4 * q] = x.cos().T[:, None, :]
        return pe[None]

    def forward(self, obs, vec, free):
        e = self.emb(vec)
        h = F.relu(self.stem(obs))
        skips = []
        for blocks, down in zip(self.enc, self.down):
            for b in blocks:
                h = b(h, e)
            skips.append(h)
            h = F.relu(down(h))
        h = self.mid1(h, e)
        B, C, H, W = h.shape
        t = (self.attn_norm(h) + self._pos(h)).flatten(2).transpose(1, 2)
        h = h + self.attn(t, t, t, need_weights=False)[0].transpose(1, 2).reshape(B, C, H, W)
        h = self.mid2(h, e)
        glob = h.mean((2, 3))
        for i in reversed(range(len(skips))):
            h = F.interpolate(h, size=skips[i].shape[-2:], mode="bilinear", align_corners=False)
            h = F.relu(self.fuse[i](torch.cat([h, skips[i]], 1)))
            for b in self.dec[i]:
                h = b(h, e)
        logits = self.log_beta.exp() * obs[:, self.n_static] + self.head(h)[:, 0]
        if self.use_sky:
            logits = logits + self.gamma * self.log_beta.exp() * obs[:, self.n_static + self.n_dyn]
        fm = free[:, None].float()
        pooled = (h * fm).sum((2, 3)) / fm.sum((2, 3)).clamp(min=1)
        return logits, self.value(torch.cat([pooled, glob, e], 1))[:, 0]


def _build_obs(net, s, u, free, placed_map):
    M = s.marginal(u)
    dyn = [M / s.m0, free.float(), u.mean(1)]
    if Site.RICH_OBS:
        t1, t2 = max(1, s.nt // 3), max(2, (2 * s.nt) // 3)
        dyn += [placed_map, u[:, :t1].mean(1), u[:, t2:].mean(1)]
    obs = torch.cat([s.static[None].expand(u.shape[0], -1, -1, -1), torch.stack(dyn, 1)], 1)
    if getattr(s, "CN", None) is not None:              # conditional-model prior (Site.attach_cond)
        obs = torch.cat([obs, s.cond_extra(u, M, placed_map)[:, None]], 1)
    elif getattr(s, "LA", None) is not None:            # learned prior (Site.attach_learned)
        r = torch.where(s.M0ok[None], (M / s.M0c[None]).clamp(0, 1), torch.ones_like(M))
        obs = torch.cat([obs, (s.LA[None] * r - s.LB * M / s.m0)[:, None]], 1)
    elif getattr(s, "LR", None) is not None:            # learned prior, ratio mode
        obs = torch.cat([obs, (s.marginal_spill(u) / s.m0 * s.LR[None])[:, None]], 1)
    elif getattr(net, "use_sky", False):
        ex = (s.marginal_spill(u) / s.m0)[:, None] if net.extra_kind == "spill" else s.sky[None, None].expand(u.shape[0], -1, -1, -1)
        obs = torch.cat([obs, ex], 1)
    return M, obs


class Surrogate:
    """Per-condition surrogate (--surr-configs): each training condition fits kernel ridge regression on its own
    physics results, k(A, B) = sum_{a in A, b in B} exp(-|a-b|^2 / 4 sigma^2) (inner product of occupancy maps
    blurred by a Gaussian of sigma cells). Offline check (experiments/surr/surr_check.py, 120 conditions, designs
    sampled after 240 groups): with sigma=2.5, lambda=0.3 the median within-group Spearman is 0.845, and picking
    1 of 32 by prediction reaches 86 % of the oracle.
    Use: each iteration, besides the physics-evaluated conditions, some more conditions are scored by the
    surrogate only and used for GRPO updates, so each condition is updated several times more often; physics
    results keep flowing in and the surrogate is refitted."""

    def __init__(self, sigma, lam, n_min, n_max, dev):
        self.sigma, self.lam, self.n_min, self.n_max, self.dev = sigma, lam, n_min, n_max, dev
        self.data = {}                                  # (site, tree) -> ([pos in full-raster coordinates], [ratio to greedy])
        self.fit = {}                                   # (site, tree) -> (X, alpha, y mean, scale, data count at fit time)

    def add(self, key, pos, R):
        d = self.data.setdefault(key, ([], []))
        d[0].append(pos)
        d[1].append(float(R))

    def ready(self, key):
        return key in self.data and len(self.data[key][1]) >= self.n_min

    def _k(self, A, B):
        out = []
        for i in range(0, A.shape[0], 256):
            d2 = ((A[i:i + 256, None, :, None, :] - B[None, :, None, :, :]) ** 2).sum(-1)
            out.append(torch.exp(-d2 / (4 * self.sigma ** 2)).sum((2, 3)))
        return torch.cat(out).double()

    def predict(self, key, pos):
        P_, Y_ = self.data[key]
        f = self.fit.get(key)
        if f is None or len(Y_) - f[4] >= 32:           # refit once enough new data has arrived
            X = torch.tensor(P_[-self.n_max:], device=self.dev, dtype=torch.float32)
            y = torch.tensor(Y_[-self.n_max:], device=self.dev, dtype=torch.float64)
            K = self._k(X, X)
            sc = K.diagonal().mean()
            al = torch.linalg.solve(K / sc + self.lam * torch.eye(len(y), device=self.dev, dtype=torch.float64), y - y.mean())
            f = self.fit[key] = (X, al, y.mean(), sc, len(Y_))
        X, al, ym, sc, _ = f
        Q = torch.tensor(pos, device=self.dev, dtype=torch.float32)
        return (ym + self._k(Q, X) / sc @ al).float()


def rollout(net, s, n_trees, B, actions=None, sample=True, grad=False, temp=1.0, ref_prior=None, crn=None):
    """Generator: yields (t, action, logp, entropy, value, cheap-objective increment[, logp_ref]) at every step. If
    actions is given they are replayed (for PPO/GRPO updates).
    crn = (group ids, per-design "varied step" k, number of groups): difference-reward sampling (--diff-groups).
    Designs of a group copy actions before step k, sample independently at step k and use the same random numbers
    after k (common random numbers), so physics differences within a group come almost only from tree k."""
    dev = s.W.device
    u = torch.zeros(B, s.nt, s.h, s.w, device=dev)
    free = s.cand[None].expand(B, -1, -1).clone()
    placed_map = torch.zeros(B, s.h, s.w, device=dev)
    placed = []
    ar = torch.arange(B, device=dev)
    for t in range(n_trees):
        with torch.no_grad():
            M, obs = _build_obs(net, s, u, free, placed_map)
            vec = torch.cat([s.vec[None].expand(B, -1), torch.full((B, 1), t / n_trees, device=dev)], 1)
        with torch.set_grad_enabled(grad):
            logits, value = net(obs, vec, free)
            logits = logits.reshape(B, -1).masked_fill(~free.reshape(B, -1), float("-inf"))
            dist = torch.distributions.Categorical(logits=logits)
            if crn is not None:
                gid, kstep, ng = crn
                U = torch.rand(B, logits.shape[1], device=dev)
                U = torch.where((t > kstep)[:, None], torch.rand(ng, logits.shape[1], device=dev)[gid], U).clamp_(1e-10, 1 - 1e-6)
                a = (logits - torch.log(-torch.log(U))).argmax(1)          # Gumbel-max: equivalent to sampling from the policy probabilities
                a = torch.where(t < kstep, actions[:, t], a)
            elif actions is not None and t < actions.shape[1]:
                a = actions[:, t]
            elif sample:                                # steps without a given action are sampled from the policy; temp > 1 spreads the samples
                a = dist.sample() if temp == 1.0 else torch.distributions.Categorical(logits=logits / temp).sample()
            else:
                a = logits.argmax(1)
            logp, ent = dist.log_prob(a), dist.entropy()
        gain = M.reshape(B, -1).gather(1, a[:, None])[:, 0]
        if ref_prior is not None:
            with torch.no_grad():
                rb, rg = ref_prior
                rlog = rb * obs[:, net.n_static]
                if getattr(net, "use_sky", False):
                    rlog = rlog + rg * rb * obs[:, net.n_static + net.n_dyn]
                rlog = rlog.reshape(B, -1).masked_fill(~free.reshape(B, -1), float("-inf"))
                logp_ref = torch.distributions.Categorical(logits=rlog).log_prob(a)
            yield t, a, logp, ent, value, gain, logp_ref
        else:
            yield t, a, logp, ent, value, gain
        with torch.no_grad():
            y, x = a // s.w, a % s.w
            placed_map[ar, y, x] = 1.0
            free &= ((s.Y - y[:, None, None]) ** 2 + (s.X - x[:, None, None]) ** 2) >= s.dia2
            u = s.stamp(u, a)
            placed.append((y, x))
            dead = ~free.reshape(B, -1).any(1)
            if bool(dead.any()) and t < n_trees - 1:
                # dead end (occasionally happens when sampling on sites with few plantable cells): these designs continue
                # with the spacing halved, and if that still fails they only avoid occupied cells. Counted in
                # DEAD_ENDS and printed in the training log.
                DEAD_ENDS[0] += int(dead.sum())
                for relax in (s.dia2 / 4.0, 0.5):
                    ok = s.cand[None].expand(B, -1, -1).clone()
                    for py, px in placed:
                        ok &= ((s.Y - py[:, None, None]) ** 2 + (s.X - px[:, None, None]) ** 2) >= relax
                    free[dead] = ok[dead]
                    dead = ~free.reshape(B, -1).any(1)
                    if not bool(dead.any()):
                        break
                assert not bool(dead.any()), "no feasible position left (fewer candidate cells than trees)"


def mutate_elite(net, s, elite, K, n_trees, temp):
    """Policy-guided local search: remove one random tree from an elite design and let the policy re-place it with
    the other trees fixed. Returns (K, n_trees) flat indices (the re-placed tree last)."""
    rows = []
    for i in torch.randint(n_trees, (K,)).tolist():
        rows.append(torch.cat([elite[:i], elite[i + 1:]]))
    base = torch.stack(rows)
    with torch.no_grad():
        return torch.stack([st[1] for st in rollout(net, s, n_trees, K, actions=base, temp=temp)], 1)


def elite_loss(net, s, elite, n_trees):
    """Imitation loss pulling the policy towards elite designs. A design is an unordered set of trees, so the target
    at each step is the remaining elite tree the policy itself currently prefers, which keeps the target order
    consistent with the policy's own order."""
    dev = s.W.device
    u = torch.zeros(1, s.nt, s.h, s.w, device=dev)
    free = s.cand[None].clone()
    placed_map = torch.zeros(1, s.h, s.w, device=dev)
    remaining = [int(v) for v in elite.tolist()]
    loss = 0.0
    for t in range(n_trees):
        with torch.no_grad():
            _, obs = _build_obs(net, s, u, free, placed_map)
            vec = torch.cat([s.vec[None], torch.full((1, 1), t / n_trees, device=dev)], 1)
        logits, _ = net(obs, vec, free)
        lp = torch.log_softmax(logits.reshape(1, -1).masked_fill(~free.reshape(1, -1), float("-inf")), 1)[0]
        rem = torch.tensor(remaining, device=dev)
        k = int(lp[rem].argmax())
        a = rem[k:k + 1]
        if not torch.isfinite(lp[a[0]]):               # an elite tree conflicts with placed trees (should not happen): skip this design
            return None
        loss = loss - lp[a[0]]
        remaining.pop(k)
        with torch.no_grad():
            y, x = a // s.w, a % s.w
            placed_map[0, y, x] = 1.0
            free &= ((s.Y - y[:, None, None]) ** 2 + (s.X - x[:, None, None]) ** 2) >= s.dia2
            u = s.stamp(u, a)
    return loss / n_trees


def exit_loss(net, s, flat, n_trees, mode, net0=None):
    """ExIt imitation loss (batch size 1). A demonstration is an unordered set of n trees: the target set at each step
    = the remaining demonstration trees; lse: -log sum p(target set), max: -max log p (as elite_loss). The state then
    advances with the demonstration tree the policy itself prefers (teacher forcing).
    If net0 (frozen initial policy) is given, KL(pi0 || pi) is computed on the same states (feasible cells only).
    Returns (mean loss, mean KL, per-step list of whether the argmax lies in the target set, mean entropy);
    returns None if a target is masked (should not happen)."""
    dev = s.W.device
    u = torch.zeros(1, s.nt, s.h, s.w, device=dev)
    free = s.cand[None].clone()
    placed_map = torch.zeros(1, s.h, s.w, device=dev)
    remaining = [int(v) for v in flat]
    loss, kl, top1, ent = 0.0, 0.0, [], 0.0
    for t in range(n_trees):
        with torch.no_grad():
            _, obs = _build_obs(net, s, u, free, placed_map)
            vec = torch.cat([s.vec[None], torch.full((1, 1), t / n_trees, device=dev)], 1)
        logits, _ = net(obs, vec, free)
        fm = free.reshape(-1).clone()                  # copy: free is updated in place below and the mask saved by autograd must not change
        lp = torch.log_softmax(logits.reshape(1, -1).masked_fill(~fm[None], float("-inf")), 1)[0]
        rem = torch.tensor(remaining, device=dev)
        lr_ = lp[rem]
        ok = torch.isfinite(lr_)
        if not bool(ok.all()):
            return None
        loss = loss - (torch.logsumexp(lr_, 0) if mode == "lse" else lr_.max())
        top1.append(int(lp.detach().argmax()) in remaining)
        with torch.no_grad():
            lpf = lp[fm]
            ent += float(-(lpf.exp() * lpf).sum())
        if net0 is not None:
            with torch.no_grad():
                l0, _ = net0(obs, vec, free)
                lp0 = torch.log_softmax(l0.reshape(1, -1).masked_fill(~fm[None], float("-inf")), 1)[0][fm]
            kl = kl + (lp0.exp() * (lp0 - lp[fm])).sum()
        k = int(lr_.detach().argmax())
        a = rem[k:k + 1]
        remaining.pop(k)
        with torch.no_grad():
            y, x = a // s.w, a % s.w
            placed_map[0, y, x] = 1.0
            free &= ((s.Y - y[:, None, None]) ** 2 + (s.X - x[:, None, None]) ** 2) >= s.dia2
            u = s.stamp(u, a)
    return loss / n_trees, kl / n_trees, top1, ent / n_trees


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exported", type=Path, default=HERE / "exported")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--phys-python", required=True)
    ap.add_argument("--train-sites", nargs="+", default=["jarntorget", "kronhuset", "bilbao_w1", "bilbao_w2"])
    ap.add_argument("--test-sites", nargs="+", default=["athens"])
    ap.add_argument("--trees", nargs="+", default=["small", "large"])
    ap.add_argument("--n-trees", type=int, default=10)
    ap.add_argument("--area", default="A", choices=["A", "B"], help="evaluation area used as the training target")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--episodes", type=int, default=32, help="designs sampled per (site, tree) per iteration")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent", type=float, default=0.003)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--beta", type=float, default=50.0)
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--arch", default="dil", choices=["dil", "unet"],
                    help="dil = small dilated CNN; unet = U-Net + global self-attention (larger, use --channels 48)")
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--registry", type=Path, default=None, help="site registry JSON: adds sites to training / held-out by their role")
    ap.add_argument("--configs-per-iter", type=int, default=8, help="number of (site, tree) conditions sampled per iteration")
    ap.add_argument("--groups", type=int, default=8)
    ap.add_argument("--workers-per-group", type=int, default=4)
    ap.add_argument("--phys-threads", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init", type=Path, default=None, help="continue training from an existing model (.pt)")
    ap.add_argument("--spill-prior", action="store_true",
                    help="shadow-spill prior: score = beta*(marginal gain + gamma*marginal gain weighted by surrounding open ground) + learned correction; weight maps from <exported>/spill/.")
    ap.add_argument("--spill2-prior", action="store_true",
                    help="additive shadow-spill prior (<exported>/spill2/, export_spill2.py): score = beta*(marginal gain + gamma*linearised spill gain) + learned correction. "
                         "With gamma init 1 the initial policy = the greedy of multisite/exp_spill2.py (without the exact top-40 re-ranking).")
    ap.add_argument("--spill2-all", action="store_true",
                    help="improved additive shadow-spill prior (exp_spill2.py --form all: spill to all ground; no re-export, computed on the GPU from area_A/W).")
    ap.add_argument("--rich-obs", action="store_true",
                    help="richer spatial inputs: ground mask area_A, early/mid/late-period weights and shade, exact placed-tree map.")
    ap.add_argument("--algo", default="ppo", choices=["ppo", "grpo"],
                    help="ppo = GAE + value network; grpo = critic-free group-relative advantage (removes cross-site baseline bias and f0 shaping distortion)")
    ap.add_argument("--kl-coef", type=float, default=0.0,
                    help="GRPO KL anchor coefficient to the initial prior policy (e.g. 0.02), prevents policy collapse")
    ap.add_argument("--adv-clip", type=float, default=3.0, help="clip range of the GRPO group-normalised advantage")
    ap.add_argument("--diff-groups", type=int, default=0,
                    help="difference-reward sampling (only with --algo grpo; 0 = off): the designs of a condition are split into this many groups; "
                         "a group shares all other trees and samples independently at one random step, whose advantage = this design - group mean")
    ap.add_argument("--gamma-init", type=float, default=0.0, help="initial value of the prior coefficient gamma (1.0 = initial policy equals the validated corrected greedy, lambda=1)")
    ap.add_argument("--sky-prior", action="store_true",
                    help="add the geometric sky-term map (<exported>/sky/) as an extra input channel and a gamma*beta*sky term to the score (gamma learnable, initially 0).")
    ap.add_argument("--prune-frac", type=float, default=0.0,
                    help="pruning experiment: zero this fraction of convolution weights with the smallest magnitude (global ranking). Use with --init and --iters 0 for evaluation only")
    ap.add_argument("--drop-blocks", type=int, nargs="*", default=[], help="pruning experiment: skip these residual blocks (0-based)")
    ap.add_argument("--lr-final", type=float, default=None, help="if given, cosine-decay the learning rate from --lr to this value; otherwise constant")
    ap.add_argument("--adv-norm", default="global", choices=["global", "config"],
                    help="advantage normalisation scope: global = all designs of an iteration together; config = per (site, tree)")
    ap.add_argument("--elite-mut", type=int, default=0,
                    help="extra \"elite design with one tree moved\" designs evaluated per condition per iteration (0 = off)")
    ap.add_argument("--mut-temp", type=float, default=3.0, help="sampling temperature when re-placing the tree")
    ap.add_argument("--sil-coef", type=float, default=0.0, help="weight of the elite-imitation loss (0 = off)")
    ap.add_argument("--sil-configs", type=int, default=16, help="number of conditions whose elite designs are imitated per iteration")
    ap.add_argument("--learned-prior", type=Path, default=None,
                    help="use the cooling maps learned by fit_out_model.py as prior (model file out_model.pt); omit for the formula prior")
    ap.add_argument("--learned-mode", default="replace", choices=["replace", "out", "ratio", "cond", "condout", "condout2", "condmix", "condratio"],
                    help="replace = both in- and out-of-shadow terms from the model; out = only the out-of-shadow term; ratio = keep the step-wise formula spill term and let the model correct its per-cell level (see Site.attach_learned); "
                         "cond / condout = conditional model (cond_model.pt from fit_cond_model.py), re-predicted after each tree, replacing both terms / only the out-of-shadow term (see Site.attach_cond)")
    ap.add_argument("--surr-configs", type=int, default=0,
                    help="extra training conditions per iteration scored only by the per-condition surrogate and used for updates (0 = off; see Surrogate)")
    ap.add_argument("--surr-runs", nargs="*", default=[], help="preload designs.jsonl of these run directories as surrogate data (only runs with the corrected physics)")
    ap.add_argument("--surr-sigma", type=float, default=2.5)
    ap.add_argument("--surr-lam", type=float, default=0.3)
    ap.add_argument("--surr-min", type=int, default=100, help="minimum number of physics results of a condition before its surrogate is used")
    ap.add_argument("--surr-max", type=int, default=1500, help="fit on at most this many most recent designs")
    # ---- expert iteration (ExIt; all off by default, in which case behaviour equals train_policy.py) ----
    ap.add_argument("--exit-demos", type=Path, default=None, help="demonstration jsonl (experiments/exit/build_demos.py), flat indices of one condition per line")
    ap.add_argument("--exit-only", action="store_true", help="imitation only: no sampling, no GRPO; --iters = number of epochs over the demonstrations")
    ap.add_argument("--exit-loss", default="lse", choices=["lse", "max"],
                    help="per-step target: lse = -log sum_{remaining demo trees} p; max = -max (as elite_loss). Teacher forcing advances with the tree the policy prefers")
    ap.add_argument("--exit-weight", default="uniform", choices=["uniform", "gap"], help="gap: w = 0.5 + 0.5*clip(gap/0.01, 0, 1)")
    ap.add_argument("--exit-coef", type=float, default=1.0)
    ap.add_argument("--exit-kl-init", type=float, default=0.0, help="add lambda*KL(pi_init || pi) on the same teacher-forced states; pi_init = frozen copy of --init")
    ap.add_argument("--exit-batch", type=int, default=32, help="number of conditions whose gradients are accumulated per Adam step")
    ap.add_argument("--exit-steps", type=int, default=0, help="in GRPO mode, imitation updates per iteration after SIL (each over --exit-batch conditions)")
    ap.add_argument("--lr-exit", type=float, default=1e-4, help="learning rate of the separate imitation Adam")
    ap.add_argument("--val-sites", type=Path, default=None,
                    help="split file (split_v1.json): its val conditions are excluded from sampling/surrogate/demonstrations and used only for model selection")
    ap.add_argument("--select-on", default="train", choices=["train", "val"], help="evaluation set used to select best.pt")
    ap.add_argument("--eval-subset", default="all", choices=["all", "val"],
                    help="val: periodic evaluations run only the validation conditions; at the end best.pt is evaluated once on all conditions (final_best)")
    a = ap.parse_args()
    Site.USE_SPILL2 = bool(a.spill2_prior or a.learned_prior)
    Site.USE_SPILL2_ALL = bool(a.spill2_all)
    Site.RICH_OBS = bool(a.rich_obs)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device(a.device)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1), encoding="utf-8")

    if a.registry:
        reg = json.loads(a.registry.read_text(encoding="utf-8"))
        a.train_sites += [k for k, v in reg.items() if v.get("role") == "train"]
        a.test_sites += [k for k, v in reg.items() if v.get("role") == "test"]
    train = [Site(a.exported / f"{s}__{t}.npz", dev) for s in a.train_sites for t in a.trees]
    test = [Site(a.exported / f"{s}__{t}.npz", dev) for s in a.test_sites for t in a.trees]
    if a.learned_prior:
        from fit_out_model import OutNet
        is_cond = a.learned_mode.startswith("cond")
        onet = OutNet(14 if is_cond else 9).to(dev)
        onet.load_state_dict(torch.load(a.learned_prior, map_location=dev))
        onet.eval()
        for q in onet.parameters():
            q.requires_grad_(False)
        with torch.no_grad():
            for s in train + test:
                if is_cond:
                    s.attach_cond(onet, a.learned_mode)
                else:
                    s.attach_learned(onet, a.learned_mode)
        del onet
        print(f"learned prior {a.learned_prior} mode {a.learned_mode}", flush=True)
    pool = PhysPool(a.phys_python, a.train_sites + a.test_sites, a.groups, a.workers_per_group, a.phys_threads,
                    a.out / "worker_logs")
    n_static = N_STATIC + (4 if a.rich_obs else 0)
    n_dyn = N_DYN + (3 if a.rich_obs else 0)
    sky_mode = "spill" if (a.spill_prior or a.spill2_prior or a.spill2_all or a.learned_prior) else a.sky_prior
    net = (UNetAttn(a.channels, beta=a.beta, sky=sky_mode, gamma0=a.gamma_init, n_static=n_static, n_dyn=n_dyn)
           if a.arch == "unet"
           else Net(a.channels, beta=a.beta, sky=sky_mode, gamma0=a.gamma_init, n_static=n_static, n_dyn=n_dyn)).to(dev)
    print(f"arch {a.arch}  algo {a.algo}  params {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M  "
          f"obs ({n_static}+{n_dyn}+{'1' if sky_mode else '0'})  "
          f"physics mode {'fix' if os.environ.get('MS_SOLWEIG_MODE') == 'fix' or os.environ.get('SOLWEIG_NO_GPU') else 'DEFAULT-GPU (biased)'}", flush=True)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location=dev))
        print(f"init from {a.init}", flush=True)
    if a.prune_frac > 0:
        ws = [m.weight for m in [net.stem, *net.convs]] if a.arch == "dil" else [m.weight for m in net.modules() if isinstance(m, nn.Conv2d) and m is not net.head]
        thr = torch.quantile(torch.cat([w.detach().abs().flatten() for w in ws]), a.prune_frac)
        with torch.no_grad():
            for w in ws:
                w.mul_((w.abs() > thr).float())
        kept = sum(int((w != 0).sum()) for w in ws); tot = sum(w.numel() for w in ws)
        print(f"pruned: kept {kept}/{tot} conv weights ({kept / tot:.2%})", flush=True)
    if a.drop_blocks:
        net.drop_blocks = set(a.drop_blocks)
        print(f"dropped blocks {sorted(net.drop_blocks)}", flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    # ---- ExIt / validation set ----
    val_keys = set()
    if a.val_sites is not None:
        sp = json.loads(a.val_sites.read_text(encoding="utf-8"))
        val_keys = {tuple(k) for k in sp["val"]}
        held_keys = {tuple(k) for k in sp.get("held_out", [])}
        tr_keys = {(x.site, x.tree) for x in train}
        assert val_keys <= tr_keys, "validation conditions must be training conditions"
        assert not (held_keys & tr_keys), "held-out conditions leaked into training"
        assert held_keys == {(x.site, x.tree) for x in test}, "held-out set does not match the split file"
        assert tr_keys == val_keys | {tuple(k) for k in sp["imit"]}, "training set does not match the split file (imit + val)"
    assert not ((a.select_on == "val" or a.eval_subset == "val") and not val_keys), "--select-on/--eval-subset val needs --val-sites"
    assert not (a.eval_subset == "val" and a.select_on == "train"), "cannot select on the training set when only the validation set is evaluated"
    demos, net0, opt_exit = [], None, None
    if a.exit_demos is not None:
        by_key0 = {(x.site, x.tree): x for x in train}
        test_keys = {(x.site, x.tree) for x in test}
        for line in a.exit_demos.open(encoding="utf-8"):
            d = json.loads(line)
            k_ = (d["site"], d["tree"])
            assert k_ not in test_keys and k_ not in val_keys, f"demonstration leak: {k_} is in the held-out or validation set"
            assert k_ in by_key0, f"demonstration condition {k_} is not in the training set"
            s_ = by_key0[k_]
            assert len(d["flat"]) == a.n_trees and s_.to_full(d["flat"]) == d["pos"], f"demonstration coordinates do not match: {k_}"
            w_ = 1.0 if a.exit_weight == "uniform" else 0.5 + 0.5 * float(np.clip(d.get("gap", 0.0) / 0.01, 0, 1))
            demos.append((s_, d["flat"], w_))
        if a.exit_kl_init > 0:
            import copy
            net0 = copy.deepcopy(net).eval()
            for q in net0.parameters():
                q.requires_grad_(False)
        opt_exit = torch.optim.Adam(net.parameters(), lr=a.lr_exit)
        print(f"ExIt demos {len(demos)} from {a.exit_demos}  loss {a.exit_loss}  weight {a.exit_weight}  kl-init {a.exit_kl_init}  "
              f"lr-exit {a.lr_exit}  only {a.exit_only}  val {len(val_keys)}", flush=True)
    assert not (a.exit_only and not demos), "--exit-only needs --exit-demos"
    exit_diag = a.out / "exit_diag.csv"
    if demos and not exit_diag.exists():
        exit_diag.write_text("iter,minutes,lr,exit_loss,exit_kl,top1,top1_s1_3,top1_s4_7,top1_s8_10,n_masked,n_cfg,entropy,beta,gamma\n", encoding="utf-8")

    def exit_update(items):
        """items: list of demonstrations; gradients accumulated over --exit-batch, one Adam step per batch. Returns diagnostics."""
        L_, K_, T_, E_, nm = [], [], [], [], 0
        for i in range(0, len(items), a.exit_batch):
            chunk = items[i:i + a.exit_batch]
            opt_exit.zero_grad()
            n_ok = 0
            for s_, fl_, w_ in chunk:
                r_ = exit_loss(net, s_, fl_, a.n_trees, a.exit_loss, net0)
                if r_ is None:
                    nm += 1
                    continue
                l_, k_, t_, e_ = r_
                (a.exit_coef * (w_ * l_ + a.exit_kl_init * k_) / len(chunk)).backward()
                L_.append(float(l_)); K_.append(float(k_)); T_.append(t_); E_.append(e_); n_ok += 1
            if n_ok:
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt_exit.step()
        T_ = np.array(T_, float) if T_ else np.full((1, a.n_trees), np.nan)
        return dict(loss=float(np.mean(L_)) if L_ else float("nan"), kl=float(np.mean(K_)) if K_ else float("nan"),
                    top1=float(np.nanmean(T_)), s13=float(np.nanmean(T_[:, :3])), s47=float(np.nanmean(T_[:, 3:7])),
                    s810=float(np.nanmean(T_[:, 7:])), nm=nm, n=len(items), ent=float(np.mean(E_)) if E_ else float("nan"))

    def write_exit_diag(it, D_):
        with exit_diag.open("a", encoding="utf-8") as fh:
            fh.write(f"{it},{(time.time() - t0) / 60:.1f},{opt_exit.param_groups[0]['lr']:.3e},{D_['loss']:.5f},{D_['kl']:.5f},"
                     f"{D_['top1']:.4f},{D_['s13']:.4f},{D_['s47']:.4f},{D_['s810']:.4f},{D_['nm']},{D_['n']},{D_['ent']:.4f},"
                     f"{net.log_beta.exp().item():.3f},{float(getattr(net, 'gamma', torch.zeros(()))):.4f}\n")
    ref_prior =(float(a.beta), float(a.gamma_init)) if (a.algo == "grpo" and a.kl_coef > 0) else None
    diag = a.out / "diag.csv"                           # per-iteration training diagnostics
    if not diag.exists():
        diag.write_text("iter,lr,entropy,approx_kl,clip_frac,explained_var,grad_norm,head_norm,beta,adv_std,ret_cv,gamma\n", encoding="utf-8")
    designs = (a.out / "designs.jsonl").open("a", encoding="utf-8")
    ref = lambda s: s.greedy_A if a.area == "A" else s.greedy_B
    surr = None
    if a.surr_configs > 0:
        surr = Surrogate(a.surr_sigma, a.surr_lam, a.surr_min, a.surr_max, dev)
        refv = {(s.site, s.tree): ref(s) for s in train}
        for rd in a.surr_runs:
            for line in (Path(rd) / "designs.jsonl").open(encoding="utf-8"):
                d = json.loads(line)
                k_ = (d["site"], d["tree"])
                if k_ in refv:
                    surr.add(k_, d["pos"], d["cool_" + a.area] / refv[k_])
        print(f"surrogate: {len(surr.data)} configs with data, {sum(surr.ready(k_) for k_ in surr.data)} ready (>= {a.surr_min}), "
              f"{sum(len(v[1]) for v in surr.data.values())} designs", flush=True)

    def physics(s, acts, tag):
        """acts: (B, n) flat indices -> list of physics results (every evaluated design is also logged to designs.jsonl)."""
        pos = [s.to_full(r) for r in acts.tolist()]
        futs = [pool.submit(s.site, s.tree, p) for p in pos]
        return pos, futs, tag

    def collect(s, pos, futs, tag, it):
        res = [f.result() for f in futs]
        for p, r in zip(pos, res):
            if "error" in r:
                raise RuntimeError(f"physics failed: {r}")
            designs.write(json.dumps({"it": it, "tag": tag, "site": s.site, "tree": s.tree, "pos": p,
                                      "cool_A": r["cool_A"], "cool_B": r["cool_B"], "objective": r["objective"]}) + "\n")
            if surr is not None and (s.site, s.tree) in by_key:
                surr.add((s.site, s.tree), p, r["cool_" + a.area] / ref(s))
        designs.flush()
        return res

    def evaluate(it, sites=None, tag="eval"):
        """Physics results of the deterministic designs (highest-scoring cell at every step) on all sites (or the given sites), as ratios to greedy."""
        net.eval()
        pend = []
        with torch.no_grad():
            for s in (train + test if sites is None else sites):
                acts = torch.stack([st[1] for st in rollout(net, s, a.n_trees, 1, sample=False)], 1)
                pend.append((s, *physics(s, acts, tag)))
        out = {}
        for s, pos, futs, tag in pend:
            r = collect(s, pos, futs, tag, it)[0]
            out[f"{s.site}_{s.tree}"] = (r["cool_A"] / s.greedy_A, r["cool_B"] / s.greedy_B)
        net.train()
        return out

    names = [f"{s.site}_{s.tree}" for s in train + test]
    log = a.out / "log.csv"
    if not log.exists():
        log.write_text("iter,minutes,evals,sample_mean,sample_max,train_eval_A,test_eval_A,beta,"
                       + ",".join(f"{n}_A" for n in names) + "," + ",".join(f"{n}_B" for n in names) + "\n", encoding="utf-8")
    t0 = time.time()
    by_key = {(x.site, x.tree): x for x in train}
    elites = {}                                         # (site, tree) -> (flat indices of the design, ratio to greedy)
    best = -1.0
    last_eval = None
    val_sites = [x for x in train if (x.site, x.tree) in val_keys]
    samp_idx = [i for i, x in enumerate(train) if (x.site, x.tree) not in val_keys]
    best_it = -1
    mean_of = lambda ev, ss: float(np.mean([ev[f"{s.site}_{s.tree}"][0] for s in ss])) if ss and all(
        f"{s.site}_{s.tree}" in ev for s in ss) else float("nan")
    for it in range(a.iters + 1):
        # ---------- evaluation ----------
        if it % a.eval_every == 0 or (a.eval_subset == "val" and it == a.iters):
            last_eval = evaluate(it, val_sites if a.eval_subset == "val" else None)
            tr = mean_of(last_eval, [s for s in train if (s.site, s.tree) not in val_keys])
            va = mean_of(last_eval, val_sites)
            te = mean_of(last_eval, test)
            torch.save(net.state_dict(), a.out / "last.pt")
            sel = va if a.select_on == "val" else tr     # model selection on training (or validation) conditions only; held-out sites are not used
            if sel > best:
                best, best_it = sel, it
                torch.save(net.state_dict(), a.out / "best.pt")
            print(f"[eval {it}] train A x{tr:.4f}  " + (f"val A x{va:.4f}  " if val_keys else "") + f"held-out A x{te:.4f}  "
                  + " ".join(f"{s.site}_{s.tree}={last_eval[f'{s.site}_{s.tree}'][0]:.3f}" for s in test if f"{s.site}_{s.tree}" in last_eval),
                  flush=True)
        if it == a.iters:
            break
        if a.exit_only:                                 # ---------- imitation only: one pass over the demonstrations ----------
            if a.lr_final is not None:
                for g_ in opt_exit.param_groups:
                    g_["lr"] = a.lr_final + 0.5 * (a.lr_exit - a.lr_final) * (1 + np.cos(np.pi * it / max(a.iters, 1)))
            net.train()
            D_ = exit_update([demos[i] for i in np.random.permutation(len(demos))])
            write_exit_diag(it, D_)
            print(f"[exit {it}] loss {D_['loss']:.4f} kl {D_['kl']:.4f} top1 {D_['top1']:.3f} "
                  f"(1-3 {D_['s13']:.3f} 4-7 {D_['s47']:.3f} 8-10 {D_['s810']:.3f}) masked {D_['nm']} ent {D_['ent']:.3f} "
                  f"beta {net.log_beta.exp().item():.2f} "
                  f"| {(time.time() - t0) / 60:.1f} min", flush=True)
            continue
        if a.lr_final is not None:
            cur_lr = a.lr_final + 0.5 * (a.lr - a.lr_final) * (1 + np.cos(np.pi * it / max(a.iters, 1)))
            for g_ in opt.param_groups:
                g_["lr"] = cur_lr
        # ---------- sampling ----------
        batch = []
        with torch.no_grad():
            for ci in (np.random.choice(len(train), min(a.configs_per_iter, len(train)), replace=False) if not val_keys
                       else np.random.choice(samp_idx, min(a.configs_per_iter, len(samp_idx)), replace=False)):
                s = train[ci]
                crn = None
                if a.algo == "grpo" and a.diff_groups > 0:
                    G = a.diff_groups
                    assert a.episodes % G == 0, "--episodes must be divisible by --diff-groups"
                    base = torch.stack([st[1] for st in rollout(net, s, a.n_trees, G)], 1)
                    gid = torch.arange(G, device=dev).repeat_interleave(a.episodes // G)
                    crn = (gid, torch.randint(0, a.n_trees, (G,), device=dev)[gid], G)
                    steps = list(rollout(net, s, a.n_trees, a.episodes, actions=base[gid], ref_prior=ref_prior, crn=crn))
                else:
                    steps = list(rollout(net, s, a.n_trees, a.episodes, ref_prior=ref_prior))
                acts = torch.stack([st[1] for st in steps], 1)
                entry = dict(s=s, acts=acts, logp=torch.stack([st[2] for st in steps], 1),
                             val=torch.stack([st[4] for st in steps], 1),
                             gain=torch.stack([st[5] for st in steps], 1), pend=physics(s, acts, "sample"))
                if ref_prior is not None:
                    entry["logp_ref"] = torch.stack([st[6] for st in steps], 1)
                if crn is not None:
                    entry["crn"] = crn
                batch.append(entry)
                key = (s.site, s.tree)
                if a.elite_mut > 0 and key in elites:
                    macts = mutate_elite(net, s, elites[key][0], a.elite_mut, a.n_trees, a.mut_temp)
                    seen = {tuple(sorted(elites[key][0].tolist()))}
                    keep = []
                    for r_ in macts:                       # drop duplicate designs to save physics evaluations
                        k_ = tuple(sorted(r_.tolist()))
                        if k_ not in seen:
                            seen.add(k_)
                            keep.append(r_)
                    if keep:
                        macts = torch.stack(keep)
                        batch[-1]["mut"] = (macts, physics(s, macts, "mut"))
        if surr is not None:                            # conditions scored by the surrogate only (no physics evaluation)
            used = {(b["s"].site, b["s"].tree) for b in batch}
            pool_k = [i for i, x in enumerate(train) if (x.site, x.tree) not in used and surr.ready((x.site, x.tree))
                      and (x.site, x.tree) not in val_keys]
            with torch.no_grad():
                for ci in np.random.choice(pool_k, min(a.surr_configs, len(pool_k)), replace=False):
                    s = train[ci]
                    steps = list(rollout(net, s, a.n_trees, a.episodes, ref_prior=ref_prior))
                    acts = torch.stack([st[1] for st in steps], 1)
                    entry = dict(s=s, acts=acts, logp=torch.stack([st[2] for st in steps], 1),
                                 val=torch.stack([st[4] for st in steps], 1), gain=torch.stack([st[5] for st in steps], 1),
                                 surr=surr.predict((s.site, s.tree), [s.to_full(r) for r in acts.tolist()]))
                    if ref_prior is not None:
                        entry["logp_ref"] = torch.stack([st[6] for st in steps], 1)
                    batch.append(entry)
        R_all = []
        S_all = []
        dstat = []                                      # difference-reward diagnostics: (within-group std / condition std, share of actions after k equal to the group's first design)
        n_mut = n_mut_better = 0
        for b in batch:
            s = b["s"]
            if "surr" in b:
                R = b["surr"]
                g_sd = R.std(unbiased=False)
                b["adv"] = (((R - R.mean()) / (g_sd + 1e-6)).clamp(-a.adv_clip, a.adv_clip) if float(g_sd) > 1e-7
                            else torch.zeros_like(R))[:, None].expand(-1, a.n_trees)
                b["ret"], b["R"] = R[:, None].expand(-1, a.n_trees), R
                S_all.append(R)
                continue
            res = collect(s, *b["pend"], it)
            R = torch.tensor([r["cool_" + a.area] / ref(s) for r in res], device=dev, dtype=torch.float32)
            key = (s.site, s.tree)                         # update this condition's elite design (best design seen)
            cand_a, cand_R = [b["acts"]], [R]
            if "mut" in b:
                mres = collect(s, *b["mut"][1], it)
                cand_a.append(b["mut"][0])
                cand_R.append(torch.tensor([r["cool_" + a.area] / ref(s) for r in mres], device=dev,
                                           dtype=torch.float32))
                n_mut_better += int((cand_R[-1] > elites[key][1]).any())
                n_mut += 1
            if a.elite_mut > 0 or a.sil_coef > 0:
                ca, cr = torch.cat(cand_a), torch.cat(cand_R)
                j = int(cr.argmax())
                if key not in elites or float(cr[j]) > elites[key][1]:
                    elites[key] = (ca[j].clone(), float(cr[j]))
            if it == 0:                                 # self-check: the GPU cheap objective must match the original implementation
                obj = torch.tensor([r["objective"] for r in res], device=dev)
                err = ((b["gain"].sum(1) - obj).abs() / obj).max().item()
                print(f"[check] {s.site}_{s.tree} cheap objective max rel diff = {err:.2e}", flush=True)
            if a.algo == "grpo":
                # critic-free group-relative advantage (GRPO): the 32 designs of a condition are compared directly with each other,
                # removing the cross-site value-baseline bias (PPO advantage sign accuracy was only 51.6 %) and the f0 shaping distortion.
                g_sd = R.std(unbiased=False)
                g_adv = ((R - R.mean()) / (g_sd + 1e-6)).clamp(-a.adv_clip, a.adv_clip) if float(g_sd) > 1e-7 else torch.zeros_like(R)
                b["adv"] = g_adv[:, None].expand(-1, a.n_trees)
                if "crn" in b and float(g_sd) > 1e-7:
                    gid, kstep, G = b["crn"]
                    m = a.episodes // G
                    gm = R.view(G, m).mean(1)
                    tt = torch.arange(a.n_trees, device=dev)[None]
                    adv_k = ((R - gm[gid]) / (g_sd + 1e-6))[:, None]                 # the varied step: this design - group mean
                    adv_pre = ((gm[gid] - gm.mean()) / (g_sd + 1e-6))[:, None]       # the shared earlier steps: group mean - mean over groups
                    b["adv"] = torch.where(tt == kstep[:, None], adv_k, torch.where(tt < kstep[:, None], adv_pre, torch.zeros_like(adv_k))
                                           ).clamp(-a.adv_clip, a.adv_clip)
                    first = b["acts"].view(G, m, -1)[:, :1].expand(-1, m, -1).reshape(a.episodes, -1)
                    later = tt > kstep[:, None]
                    dstat.append((float(R.view(G, m).std(1, unbiased=False).mean() / g_sd),
                                  float(((b["acts"] == first) & later).sum() / later.sum().clamp(min=1))))
                b["ret"] = R[:, None].expand(-1, a.n_trees)
                b["R"] = R
            else:
                rew = b["gain"] / s.greedy_obj
                rew[:, -1] += R - rew.sum(1)
                adv = torch.zeros_like(rew)
                g = torch.zeros(rew.shape[0], device=dev)
                for t in reversed(range(a.n_trees)):       # GAE, gamma = 1
                    nv = b["val"][:, t + 1] if t + 1 < a.n_trees else 0.0
                    g = rew[:, t] + nv - b["val"][:, t] + a.lam * g
                    adv[:, t] = g
                b["adv"], b["ret"], b["R"] = adv, adv + b["val"], R
            R_all.append(R)
        allv = torch.cat([b["adv"].flatten() for b in batch])
        mu, sd = allv.mean(), allv.std() + 1e-8
        for b in batch:                                 # GRPO is already group-normalised; PPO follows adv_norm
            if a.algo == "grpo":
                b["mu"], b["sd"] = torch.tensor(0.0, device=dev), torch.tensor(1.0, device=dev)
            else:
                b["mu"], b["sd"] = (b["adv"].mean(), b["adv"].std() + 1e-8) if a.adv_norm == "config" else (mu, sd)
        D = {"ent": [], "kl": [], "clip": [], "gn": []}
        # ---------- PPO / GRPO update (replay per design; step-wise backward to save GPU memory) ----------
        for _ in range(a.epochs):
            for bi in np.random.permutation(len(batch)):
                b = batch[bi]
                perm = torch.randperm(a.episodes, device=dev)
                for i in range(0, a.episodes, a.minibatch):
                    idx = perm[i:i + a.minibatch]
                    opt.zero_grad()
                    for t, _, logp, ent, value, _ in rollout(net, b["s"], a.n_trees, len(idx), actions=b["acts"][idx], grad=True):
                        ad = (b["adv"][idx, t] - b["mu"]) / b["sd"]
                        ratio = (logp - b["logp"][idx, t]).exp()
                        with torch.no_grad():
                            D["ent"].append(float(ent.mean()))
                            D["kl"].append(float((b["logp"][idx, t] - logp).mean()))
                            D["clip"].append(float(((ratio - 1).abs() > a.clip).float().mean()))
                        pg = -torch.min(ratio * ad, ratio.clamp(1 - a.clip, 1 + a.clip) * ad).mean()
                        if a.algo == "grpo":
                            loss_t = pg - a.ent * ent.mean()
                            if ref_prior is not None:
                                log_r = (b["logp_ref"][idx, t] - logp).clamp(-10.0, 10.0)
                                kl_ref = (log_r.exp() - log_r - 1.0).mean()
                                loss_t = loss_t + a.kl_coef * kl_ref
                            (loss_t / a.n_trees).backward()
                        else:
                            vf = F.mse_loss(value, b["ret"][idx, t])
                            ((pg + 0.5 * vf - a.ent * ent.mean()) / a.n_trees).backward()
                    D["gn"].append(float(nn.utils.clip_grad_norm_(net.parameters(), 0.5)))
                    opt.step()
        if a.sil_coef > 0 and elites:                   # elite imitation: a random set of conditions each iteration (not limited to those sampled this iteration)
            good = [k for k, v in elites.items() if v[1] > 1.0]     # only imitate elites better than greedy
            for ki in np.random.permutation(len(good))[:a.sil_configs]:
                key = good[ki]
                l = elite_loss(net, by_key[key], elites[key][0], a.n_trees)
                if l is not None:
                    opt.zero_grad()
                    (a.sil_coef * l).backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                    opt.step()
        if demos and a.exit_steps > 0:                  # GRPO + imitation: exit_steps extra imitation updates per iteration
            pick = np.random.choice(len(demos), min(a.exit_steps * a.exit_batch, len(demos)), replace=False)
            write_exit_diag(it, exit_update([demos[i] for i in pick]))
        Rc = torch.cat(R_all)
        with torch.no_grad():
            rets = torch.cat([b["ret"].flatten() for b in batch]); vals = torch.cat([b["val"].flatten() for b in batch])
            ev_ = float(1 - (rets - vals).var() / (rets.var() + 1e-12))
            ret_cv = float(np.mean([float(b["R"].std() / b["R"].mean()) for b in batch]))
        with diag.open("a", encoding="utf-8") as fh:
            fh.write(f"{it},{opt.param_groups[0]['lr']:.3e},{np.mean(D['ent']):.4f},{np.mean(D['kl']):.5f},{np.mean(D['clip']):.4f},"
                     f"{ev_:.4f},{np.mean(D['gn']):.4f},{float(net.head.weight.norm()):.4f},{net.log_beta.exp().item():.2f},{float(sd):.4f},{ret_cv:.4f},{float(getattr(net, 'gamma', torch.zeros(()))):.4f}\n")
        mins = (time.time() - t0) / 60
        tr = mean_of(last_eval, [s for s in train if (s.site, s.tree) not in val_keys]) if val_keys else float(np.mean([last_eval[f"{s.site}_{s.tree}"][0] for s in train]))
        te = mean_of(last_eval, test) if test else float("nan")
        NA = (float("nan"), float("nan"))
        with log.open("a", encoding="utf-8") as f:
            f.write(f"{it},{mins:.1f},{pool.n_done},{Rc.mean():.4f},{Rc.max():.4f},{tr:.4f},{te:.4f},{net.log_beta.exp().item():.2f},"
                    + ",".join(f"{last_eval.get(n, NA)[0]:.4f}" for n in names) + "," + ",".join(f"{last_eval.get(n, NA)[1]:.4f}" for n in names) + "\n")
        print(f"[it {it}] sample mean x{Rc.mean():.4f} max x{Rc.max():.4f} | "
              + " ".join(f"{b['s'].site[-9:]}{b['s'].tree[0]}={b['R'].mean():.3f}" for b in batch if "surr" not in b)
              + (f" | surrogate configs {len(S_all)} pred mean x{torch.cat(S_all).mean():.4f}" if S_all else "")
              + (f" | elites {len(elites)} mean x{np.mean([v[1] for v in elites.values()]):.4f} mut-improved {n_mut_better}/{n_mut}"
                 if elites else "")
              + (f" | diff within-group/config sd {np.mean([d[0] for d in dstat]):.2f} later-same {np.mean([d[1] for d in dstat]):.2f}" if dstat else "")
              + f" | evals {pool.n_done} restarts {pool.n_restart} dead-ends {DEAD_ENDS[0]} {mins:.1f} min", flush=True)
    done = {"best_train_eval_A": best, "minutes": (time.time() - t0) / 60, "evals": pool.n_done, "final_eval": last_eval}
    if val_keys or a.select_on == "val" or a.eval_subset == "val":
        # evaluate best.pt (selected on validation or training) once on all conditions: the primary ExIt end point (held-out conditions are looked at only here)
        assert best_it >= 0, "no valid selection score (NaN) was ever obtained; best.pt was not written by this run"
        import re as _re
        sp = json.loads(a.val_sites.read_text(encoding="utf-8")) if a.val_sites else {}
        vc = set(sp.get("val_cities", []))
        grp = lambda ks: [x for x in train + test if (x.site, x.tree) in {tuple(k) for k in ks}]
        imit_ = [x for x in train if (x.site, x.tree) not in val_keys]
        test_nv = [x for x in test if _re.sub(r"_t\d{4}_\d{4}$", "", x.site) not in vc]

        def summarize(fe):
            return {"train_all_A": mean_of(fe, train), "imit_A": mean_of(fe, imit_), "val_A": mean_of(fe, val_sites),
                    "test_A": mean_of(fe, test), "test_excl_valcity_A": mean_of(fe, test_nv), "n_test_excl_valcity": len(test_nv),
                    "unseen_A": mean_of(fe, grp(sp.get("unseen", []))), "seen_A": mean_of(fe, grp(sp.get("seen", []))),
                    "test_small_A": mean_of(fe, [x for x in test if x.tree == "small"]),
                    "test_large_A": mean_of(fe, [x for x in test if x.tree == "large"])}
        fmt = lambda d: "  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in d.items())
        if best_it != a.iters:                          # diagnostic: the last-iteration model (not used for selection)
            fl_ = evaluate(a.iters, None, "final_last")
            done.update(final_last_summary=summarize(fl_), final_last_eval=fl_)
            print("[final_last] " + fmt(done["final_last_summary"]), flush=True)
        net.load_state_dict(torch.load(a.out / "best.pt", map_location=dev))
        fe = evaluate(a.iters, None, "final_best")
        summ = {"best_it": best_it, "select_on": a.select_on, "best_sel": best, **summarize(fe)}
        if best_it == a.iters:
            done.update(final_last_summary=summ, final_last_eval=fe)
        done.update(final_best_summary=summ, final_best_eval=fe, best_train_eval_A=(best if a.select_on == "train" else float("nan")),
                    best_sel=best)
        print("[final_best] " + fmt(summ), flush=True)
    (a.out / "done.json").write_text(json.dumps(done, indent=1), encoding="utf-8")
    os._exit(0)


if __name__ == "__main__":
    main()
