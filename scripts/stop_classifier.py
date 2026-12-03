"""Dedicated stop classifier for the build student (2026-12-03): "is the build over?" = nothing pickable is left (or
the tower is full) AND no block is in the jaws, from the student's camera inputs over the last 3.1 s.

Model (StopClassifier): a FROZEN copy of a build student's image encoders (+ its input norms), its own token MLP,
causal temporal conv (same CONTEXT as the student) and a 1-logit head. Independent of the student being trained, so it
can gate any checkpoint. Run time: StopBuffer keeps its own token history (TokenBuffer-style).

  collect: from-home build episodes (0-3 pickable blocks, random prebuilt towers, some never-pickable blocks), half
           driven by the expert (finished builds, home + hold), half by the student (its own failure states);
           every step's inputs + the sim label are kept in memory, per episode.
  train:   episode-level 80/20 split, balanced windows (as many done as not-done targets per batch), BCE.
  report:  precision / recall per block count on the held-out episodes at the threshold with >= --precision on
           validation (premature stops cost more than late ones).

  HF_HUB_OFFLINE=1 .venv/bin/python scripts/stop_classifier.py --steps 60000 --out runs/stop_clf
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stacking import ROOT  # noqa: E402
from stacking.temporal import CONTEXT, CausalBlock, DILATIONS, TemporalStudent, TokenBuffer, VEC_KEYS  # noqa: E402
from stacking.ppo import RunningNorm, make_encoder, mlp  # noqa: E402
from build_dagger import ACT_KEYS  # noqa: E402


class StopClassifier(nn.Module):
    def __init__(self, dims, d=128):
        super().__init__()
        self.d = d
        self.norms = nn.ModuleDict({k: RunningNorm(dims[k][0]) for k in VEC_KEYS})
        c, s, _ = dims["depth"]
        self.encoder = make_encoder("r18s", c, s, False)
        wc, ws, _ = dims["wrist"]
        self.wrist_encoder = make_encoder("r18s", wc, ws, False)
        for e in (self.encoder, self.wrist_encoder):
            e.freeze_bn = True
            for p in e.parameters():
                p.requires_grad_(False)
        n_vec = sum(dims[k][0] for k in VEC_KEYS)
        self.token = nn.Sequential(nn.Linear(512 + n_vec, d), nn.ELU(), nn.Linear(d, d), nn.ELU())
        self.tcn = nn.ModuleList([CausalBlock(d, k) for k in DILATIONS])
        self.head = mlp(2 * d, (128,), 1)

    @torch.no_grad()
    def latents(self, obs):
        return torch.cat([self.encoder(obs["depth"]), self.wrist_encoder(obs["wrist"])], -1)

    def tokens_from(self, z, obs):
        return self.token(torch.cat([z] + [self.norms[k](obs[k]) for k in VEC_KEYS], -1))

    def logit(self, tok_seq):
        x = tok_seq.transpose(1, 2)
        for b in self.tcn:
            x = b(x)
        h = x.transpose(1, 2)[:, -1]
        return self.head(torch.cat([h, tok_seq[:, -1]], -1))[:, 0]

    @classmethod
    def from_student(cls, ck):
        dims = {k: tuple(v) for k, v in ck["dims"].items()}
        m = cls(dims)
        sd = ck["model"]
        own = m.state_dict()
        sub = {k: v for k, v in sd.items() if k.startswith(("encoder.", "wrist_encoder.", "norms.proprio.", "norms.cam."))
               and k in own and own[k].shape == v.shape}
        m.load_state_dict(sub, strict=False)
        return m, dims


class StopBuffer:
    """Run-time history for the classifier (n envs); same padding rule as TokenBuffer."""

    def __init__(self, m, n, dev):
        self.m = m
        self.buf = torch.zeros(n, CONTEXT, m.d, device=dev)
        self.fresh = torch.ones(n, dtype=torch.bool, device=dev)

    def reset(self, mask):
        self.fresh |= torch.as_tensor(np.asarray(mask, bool), device=self.buf.device)

    @torch.no_grad()
    def prob(self, obs):
        tok = self.m.tokens_from(self.m.latents(obs), obs)
        self.buf = torch.cat([self.buf[:, 1:], tok[:, None]], 1)
        if self.fresh.any():
            self.buf[self.fresh] = tok[self.fresh][:, None].expand(-1, CONTEXT, -1)
            self.fresh[:] = False
        return torch.sigmoid(self.m.logit(self.buf))


def collect(args, dev):
    from stacking.da_obs import DAProcessor
    from stacking.env import StackingEnv
    from stacking.vecenv_shm import SharedVecEnv
    ck = torch.load(ROOT / args.student, map_location="cpu", weights_only=False)
    kw = dict(ck["env"], eval_mode=True)
    student = TemporalStudent({k: tuple(v) for k, v in ck["dims"].items()}, pretrained=False).to(dev).eval()
    student.load_state_dict(ck["model"])
    probe = StackingEnv(**kw, seed=0)
    dap = DAProcessor(dev, px=196, S=probe.S, wrist_S=ck["args"].get("wrist_size"))
    venv = SharedVecEnv(args.envs, kw, probe.observation_space, seed=args.seed, groups=1)
    del probe
    rng = np.random.default_rng(args.seed)

    def opts():
        pp = np.array([float(x) for x in args.pick_probs.split(",")])
        return {"n_pick": int(rng.choice(len(pp), p=pp / pp.sum())), "n_pre": None, "max_steps": args.max_ep}
    op = [opts() for _ in range(args.envs)]
    obs = dap(venv.reset(op))
    buf = TokenBuffer(student, args.envs, dev)
    expert = rng.random(args.envs) < 0.5
    cur = [defaultdict(list) for _ in range(args.envs)]
    eps, total, t0 = [], 0, time.time()
    while total < args.steps:
        a = buf.act({k: torch.as_tensor(obs[k], device=dev).float() for k in ACT_KEYS}).clamp(-1, 1).cpu().numpy()
        a = np.where(expert[:, None], obs["expert"][:, :5], np.clip(a + rng.normal(0, 0.05, a.shape), -1, 1)).astype(np.float32)
        for j in range(args.envs):
            for k in ACT_KEYS:
                cur[j][k].append(obs[k][j].astype(np.float16 if k in ("depth", "wrist") else np.float32))
            cur[j]["y"].append(float(obs["build_label"][j, 0] > 0.5 and obs["build_label"][j, 3] < 0.5))
        venv.step_async(0, a, op)
        obs, _, infos = venv.step_wait(0)
        obs = dap(obs)
        total += args.envs
        done = np.zeros(args.envs, bool)
        for j, inf in enumerate(infos):
            if "episode" in inf:
                e = {k: np.stack(v) for k, v in cur[j].items()}
                e["count"] = inf["episode"]["build"]["n_pick"]
                e["expert"] = bool(expert[j])
                eps.append(e)
                cur[j] = defaultdict(list)
                expert[j] = rng.random() < 0.5
                op[j] = opts()
                done[j] = True
        buf.reset(done)
        if len(eps) and len(eps) % 20 == 0 and done.any():
            print(f"{total} steps, {len(eps)} episodes, done frac {np.mean(np.concatenate([e['y'] for e in eps])):.3f}, "
                  f"{total / (time.time() - t0):.0f} sps", flush=True)
    venv.close()
    return eps, ck


def windows(ep_list, idx_pairs):
    """idx_pairs: (episode, t) -> dict of (B, CONTEXT, ...) tensors with episode-start padding."""
    out = {k: [] for k in ACT_KEYS}
    y = []
    for e, t in idx_pairs:
        ep = ep_list[e]
        ix = np.maximum(np.arange(t - CONTEXT + 1, t + 1), 0)
        for k in ACT_KEYS:
            out[k].append(ep[k][ix])
        y.append(ep["y"][t])
    return {k: np.stack(v) for k, v in out.items()}, np.array(y, np.float32)


def augment(W, rng, s):
    """Per-window input augmentation (training only): depth value noise / offset (valid pixels), wrist inverse-depth
    scale + noise, small camera-info noise."""
    B = W["proprio"].shape[0]
    d = W["depth"].astype(np.float32)
    mask = d[:, :, 1:2] > 0.5
    d[:, :, :1] += mask * (rng.normal(0, 0.05 * s, d[:, :, :1].shape) + rng.normal(0, 0.1 * s, (B, 1, 1, 1, 1)))
    w = W["wrist"].astype(np.float32) * rng.uniform(1 - 0.15 * s, 1 + 0.15 * s, (B, 1, 1, 1, 1))
    w += rng.normal(0, 0.05 * s, w.shape)
    cam = W["cam"] + rng.normal(0, 0.02 * s, W["cam"].shape).astype(np.float32)
    return dict(W, depth=d.astype(np.float32), wrist=w.astype(np.float32), cam=cam.astype(np.float32))


def forward(m, W, dev):
    B = W["proprio"].shape[0]
    flat = {k: torch.as_tensor(np.asarray(v.reshape(B * CONTEXT, *v.shape[2:]), np.float32), device=dev) for k, v in W.items()}
    z = m.latents(flat)
    tok = m.tokens_from(z, flat).reshape(B, CONTEXT, -1)
    return m.logit(tok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default="runs/mac_build_s0/best_home_1p74M.pt")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--max-ep", type=int, default=400)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--precision", type=float, default=0.95)
    ap.add_argument("--pick-probs", default="0.15,0.2,0.25,0.25,0.15", help="P(pickable blocks = 0, 1, ...)")
    ap.add_argument("--augment", type=float, default=1.0, help="0 = no input augmentation in training")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="runs/stop_clf")
    args = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "episodes.pt"
    if cache.exists():                                 # a crash after collection does not lose the data
        eps = torch.load(cache, weights_only=False)
        ck = torch.load(ROOT / args.student, map_location="cpu", weights_only=False)
        print(f"loaded {len(eps)} cached episodes", flush=True)
    else:
        eps, ck = collect(args, dev)
        torch.save(eps, cache)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(eps))
    n_val = max(1, len(eps) // 5)
    val_e, tr_e = order[:n_val], order[n_val:]
    pos = [(e, t) for e in tr_e for t in np.nonzero(eps[e]["y"] > 0.5)[0]]
    neg = [(e, t) for e in tr_e for t in np.nonzero(eps[e]["y"] < 0.5)[0]]
    print(f"train frames: {len(pos)} done / {len(neg)} not-done; val episodes {len(val_e)}", flush=True)
    m, dims = StopClassifier.from_student(ck)
    m = m.to(dev)
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=3e-4)
    for it in range(args.iters):
        h = args.batch // 2
        pairs = [pos[i] for i in rng.integers(0, len(pos), h)] + [neg[i] for i in rng.integers(0, len(neg), h)]
        W, y = windows(eps, pairs)
        if args.augment > 0:
            W = augment(W, rng, args.augment)
        loss = F.binary_cross_entropy_with_logits(forward(m, W, dev), torch.as_tensor(y, device=dev))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 250 == 0:
            print(f"it {it} loss {loss.item():.4f}", flush=True)
    # held-out evaluation (every frame of the validation episodes)
    m.eval()
    P, Y, C, E = [], [], [], []
    with torch.no_grad():
        for e in val_e:
            T = len(eps[e]["y"])
            for s in range(0, T, 128):
                W, y = windows(eps, [(e, t) for t in range(s, min(T, s + 128))])
                P.append(torch.sigmoid(forward(m, W, dev)).cpu().numpy())
                Y.append(y)
                C.append(np.full(len(y), eps[e]["count"]))
                E.append(np.full(len(y), e))
    P, Y, C, E = np.concatenate(P), np.concatenate(Y), np.concatenate(C), np.concatenate(E)
    cal = np.isin(E, val_e[: len(val_e) // 2])     # threshold chosen on half the held-out episodes, reported on the rest
    thr = 0.99
    for t_ in np.linspace(0.3, 0.99, 70):
        pr = (P > t_) & cal
        if pr.sum() and (pr & (Y > 0.5)).sum() / pr.sum() >= args.precision:
            thr = float(t_)
            break
    test = ~cal

    def pr_at(mask, t_):
        pr, lab = P[mask] > t_, Y[mask] > 0.5
        tp = int((pr & lab).sum())
        return {"frames": int(mask.sum()), "done_frac": float(lab.mean()) if mask.any() else None,
                "precision": tp / max(1, int(pr.sum())), "recall": tp / max(1, int(lab.sum())),
                "false_done_frac": float((pr & ~lab).sum() / max(1, int((~lab).sum())))}
    rep = {"threshold": thr, "target_precision": args.precision,
           "per_count": {int(c): pr_at(test & (C == c), thr) for c in np.unique(C)}, "all": pr_at(test, thr),
           "all_at_0.5": pr_at(test, 0.5),
           "train_frames": {"done": len(pos), "not_done": len(neg)}, "episodes": len(eps), "val_episodes": int(n_val)}
    print(json.dumps(rep, indent=1), flush=True)
    torch.save({"model": m.state_dict(), "dims": {k: list(v) for k, v in dims.items()}, "threshold": thr,
                "student": args.student, "report": rep}, out / "model.pt")
    (out / "report.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
