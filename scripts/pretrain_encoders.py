"""Supervised pretraining of the image encoders in simulation (labels are free), before RL.

  .venv/bin/python scripts/pretrain_encoders.py gen   --n 100000 --workers 8      # -> data/pretrain_enc/*.npz
  .venv/bin/python scripts/pretrain_encoders.py train --epochs 12                  # -> runs/pretrain_enc/enc_r18s.pt

Frames come from the same env the RL uses (wide random Kinect viewpoints, randomized wrist lens/mount, sensor and
estimator noise), driven by the scripted stacker with action noise so approach, grasp, lift and place states all
appear. Targets: the visible block / support geometry for the Kinect encoder (with the camera-info vector as a head
input) and gripper-frame block / support geometry for the wrist encoder (masked when out of view): exactly the v2
auxiliary losses of stacking/ppo.py, so the heads keep training during RL.
Then: scripts/train.py ... --enc r18s --aux v2 --pretrained-enc runs/pretrain_enc/enc_r18s.pt
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stacking import ROOT  # noqa: E402

DATA = ROOT / "data" / "pretrain_enc"
OUT = ROOT / "runs" / "pretrain_enc"
ENV_KW = dict(obs_mode="depth", rand="full", viewpoint="wide", n_views=1, wrist=True)


def _gen_worker(args):
    wid, n, seed = args
    from stacking.env import StackingEnv
    from stacking.scripted import ScriptedStacker
    rng = np.random.default_rng(seed)
    env = StackingEnv(stage=1, seed=seed, **ENV_KW)
    pol = ScriptedStacker(env)
    buf = {k: [] for k in ("depth", "mask", "cam", "wrist", "priv", "wrist_label")}
    got, t0 = 0, time.time()
    while got < n:
        stage = int(rng.choice([1, 2, 3, 5], p=[0.35, 0.3, 0.2, 0.15]))
        try:
            obs, _ = env.reset(seed=int(rng.integers(1 << 31)),
                               options={"stage": stage, "vp_scale": float(rng.uniform(0, 1))})
        except RuntimeError:                       # rare: block poses could not be packed apart -> new episode
            continue
        pol.reset()
        noise = rng.uniform(0.0, 0.6)
        for step in range(int(rng.integers(40, 160))):
            a = np.asarray(pol(obs), np.float32)
            if rng.random() < 0.15:
                a = rng.uniform(-1, 1, 5).astype(np.float32)        # occasional random action: off-script states
            a = np.clip(a + rng.normal(0, noise, 5), -1, 1)
            obs, _, term, trunc, _ = env.step(a)
            if step % 3 == 0:
                d = obs["depth"]
                buf["depth"].append(np.clip(np.round(d[0] * 40), -127, 127).astype(np.int8))
                buf["mask"].append((d[1] > 0.5).astype(np.uint8))
                buf["cam"].append(obs["cam"])
                buf["wrist"].append(np.clip(np.round(obs["wrist"][0] * 25), -127, 127).astype(np.int8))
                buf["priv"].append(obs["priv"])
                buf["wrist_label"].append(obs["wrist_label"])
                got += 1
            if term or trunc or got >= n:
                break
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez(DATA / f"shard_{seed}.npz", **{k: np.stack(v) for k, v in buf.items()})
    return wid, got, time.time() - t0


def gen(a):
    per = a.n // a.workers
    ctx = mp.get_context("spawn")
    t0 = time.time()
    with ctx.Pool(a.workers) as pool:
        for wid, got, dt in pool.imap_unordered(_gen_worker, [(w, per, a.seed + w) for w in range(a.workers)]):
            print(f"worker {wid}: {got} frames in {dt / 60:.1f} min", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {DATA}")


def load_data():
    shards = sorted(DATA.glob("shard_*.npz"))
    parts = [dict(np.load(f)) for f in shards]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def to_obs(D, idx, dev):
    import torch
    d = torch.as_tensor(D["depth"][idx], device=dev).float() / 40
    m = torch.as_tensor(D["mask"][idx], device=dev).float()
    return {"depth": torch.stack([d, m], 1),
            "cam": torch.as_tensor(D["cam"][idx], device=dev),
            "wrist": (torch.as_tensor(D["wrist"][idx], device=dev).float() / 25)[:, None],
            "priv": torch.as_tensor(D["priv"][idx], device=dev),
            "wrist_label": torch.as_tensor(D["wrist_label"][idx], device=dev)}


def train(a):
    import torch
    from stacking.env import StackingEnv
    from stacking.ppo import ActorCritic
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    D = load_data()
    N = len(D["priv"])
    rng = np.random.default_rng(0)
    perm = rng.permutation(N)
    nv = min(max(2000, N // 20), N // 5)
    val, tr = perm[:nv], perm[nv:]
    print(f"{N} frames ({len(tr)} train / {len(val)} val), device {dev}", flush=True)
    probe = StackingEnv(stage=1, seed=0, **ENV_KW)
    model = ActorCritic(probe.observation_space, 5, "depth", enc=a.enc, aux="v2").to(dev)
    del probe
    for enc in (model.encoder, model.wrist_encoder):
        enc.freeze_bn = False                     # pretraining learns BatchNorm statistics for depth images
    with torch.no_grad():                         # normaliser statistics of the targets / camera info
        for i in range(0, len(tr), 4096):
            o = to_obs(D, tr[i:i + 4096], dev)
            model.norms["cam"].update(o["cam"]); model.norms["priv"].update(o["priv"])
    params = [p for n_, p in model.named_parameters() if n_.startswith(("encoder.", "wrist_encoder.", "geo.", "wrist_geo."))]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(tr) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    pidx = model.geo_idx

    def evaluate():
        model.eval()
        ek, ew, nw = [], [], 0
        with torch.no_grad():
            for i in range(0, len(val), 512):
                o = to_obs(D, val[i:i + 512], dev)
                nm = model.norms["priv"]
                z = model.encoder(o["depth"])
                pred = model.geo(torch.cat([z, model.norms["cam"](o["cam"])], -1))
                pred_raw = pred * torch.sqrt(nm.var[pidx] + 1e-8) + nm.mean[pidx]
                tgt_raw = o["priv"][:, pidx]
                ek.append((pred_raw[:, :3] - tgt_raw[:, :3]).norm(dim=1) * 10)       # nearest block rel. TCP, cm
                wp = model.wrist_geo(model.wrist_encoder(o["wrist"]))
                vis = o["wrist_label"][:, 5] > 0.5
                ew.append(((wp[:, :3] - o["wrist_label"][:, :3]).norm(dim=1) * 10)[vis])
        model.train()
        ek, ew = torch.cat(ek).cpu().numpy(), torch.cat(ew).cpu().numpy()
        return float(np.median(ek)), float(np.median(ew)) if len(ew) else float("nan"), len(ew)

    model.train()
    t0, it = time.time(), 0
    for ep in range(a.epochs):
        rng.shuffle(tr)
        tot = {}
        for i in range(0, len(tr) - a.batch + 1, a.batch):
            o = to_obs(D, tr[i:i + a.batch], dev)
            if a.aug:                              # mild extra robustness: random pixel dropout on the Kinect
                drop = (torch.rand_like(o["depth"][:, :1]) < 0.03).float()
                o["depth"] = o["depth"] * (1 - drop)
            gl = model.geo_losses(o)
            loss = gl["geo"] + gl["wgeo"]
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
            for k, v in gl.items():
                tot[k] = tot.get(k, 0.0) + v.item()
            it += 1
        nb = max(1, len(tr) // a.batch)
        mk, mw, nv = evaluate()
        print(f"epoch {ep + 1}/{a.epochs}  loss geo {tot['geo'] / nb:.3f} wrist {tot['wgeo'] / nb:.3f}  |  val: Kinect "
              f"nearest-block error {mk:.2f} cm, wrist (visible, n={nv}) {mw:.2f} cm  [{(time.time() - t0) / 60:.1f} min]", flush=True)
    for enc in (model.encoder, model.wrist_encoder):
        enc.freeze_bn = True
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"enc_{a.enc}.pt"
    torch.save({"model": model.state_dict(), "args": vars(a), "frames": N,
                "val_cm": {"kinect_nearest_block": mk, "wrist_visible_block": mw}}, path)
    print(f"saved {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "train"])
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=5000)
    ap.add_argument("--enc", default="r18s", choices=["r18s", "cnn"])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--aug", action="store_true")
    a = ap.parse_args()
    gen(a) if a.cmd == "gen" else train(a)
