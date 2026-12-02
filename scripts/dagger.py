"""DAgger: supervised imitation of the scripted privileged expert (stacking/expert.py) for the state teacher.

Each iteration rolls out N envs; per episode the executed actions come from the expert with probability beta
(decaying), otherwise from the current policy (mean + small noise). Every visited state is labelled with the
expert's action; the actor is trained on the aggregated dataset (clip-aware MSE: past +-1 in the expert's direction
is the same executed action). The resulting checkpoint loads in scripts/train.py --init for PPO fine-tuning.

  .venv/bin/python scripts/dagger.py --init runs/init/teacher_s2_bc_4p56M.pt --name teacher_s2_dagger
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking import ROOT  # noqa: E402
from stacking.env import StackingEnv  # noqa: E402
from stacking.ppo import ActorCritic  # noqa: E402
from stacking.vecenv import SubprocVecEnv  # noqa: E402

KEYS = ["proprio", "goal", "priv"]


def bc_loss(mu, t, w):
    diff = mu - t
    diff = torch.where(((t >= 0.999) & (diff > 0)) | ((t <= -0.999) & (diff < 0)), torch.zeros_like(diff), diff)
    se = (diff ** 2).mean(-1)
    return (se * w).sum() / w.sum().clamp(min=1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--steps-per-iter", type=int, default=250, help="per env")
    ap.add_argument("--beta0", type=float, default=0.8)
    ap.add_argument("--beta-decay", type=float, default=0.85)
    ap.add_argument("--beta-min", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-data", type=int, default=600_000)
    ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("--reverse-prob", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calib-dz", type=float, default=0.03)
    ap.add_argument("--device", default="cpu", help="where the BC updates run (cuda on a GPU box); rollouts use a CPU copy")
    ap.add_argument("--floor-place-prob", type=float, default=0.0, help="stage 2: share of episodes placing on the empty stack spot (tower level 0)")
    ap.add_argument("--stage", type=int, default=2, help="1 = lift (expert grasps centred, lifts 5.5 cm), 2 = place")
    ap.add_argument("--task", default="task_v1")
    ap.add_argument("--rand-cfg", default="randomization_v1")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    out = ROOT / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    ck0 = torch.load(args.init, map_location="cpu", weights_only=False)
    a0 = dict(ck0["args"])
    env_kwargs = dict(stage=args.stage, obs_mode="state", task_cfg=args.task, rand_cfg=args.rand_cfg, rand="full", calib_noise=True, servo=a0.get("servo", "sysid"),
                      ctrl_i=a0.get("ctrl_i", 0.3), grip=a0.get("grip", "binary"), hist=a0.get("hist", 0),
                      block_steps=a0.get("block_steps") or 250, expert=True, expert_grasp=True,
                      calib_dz=args.calib_dz, full_lift_horizon=True, floor_place_prob=args.floor_place_prob)
    probe = StackingEnv(**env_kwargs, seed=args.seed)
    model = ActorCritic(probe.observation_space, 5, "state")
    print("init:", model.load_state_dict(ck0["model"], strict=False), flush=True)
    del probe
    import copy
    pol = copy.deepcopy(model)                      # CPU copy for the rollouts
    model.to(args.device)
    opt = torch.optim.Adam(model.actor.parameters(), lr=args.lr)   # norms frozen (PPO-compatible), critic untouched
    venv = SubprocVecEnv(args.envs, env_kwargs, seed=args.seed)
    opts = [{"stage": args.stage, "reverse_radius": 0.15, "reverse_prob": args.reverse_prob}] * args.envs
    obs = venv.reset(opts)
    rng = np.random.default_rng(args.seed)
    data = {k: [] for k in KEYS + ["t", "w"]}
    driver = rng.random(args.envs) < args.beta0          # True = expert drives this episode
    beta = args.beta0
    log = open(out / "metrics.jsonl", "a")
    best = -1
    for it in range(1, args.iters + 1):
        t0 = time.time()
        ep_pol, ep_exp = [], []
        pol.load_state_dict(model.state_dict())
        pol.eval()
        for _ in range(args.steps_per_iter):
            ot = {k: torch.as_tensor(obs[k]) for k in KEYS}
            with torch.no_grad():
                mu = pol.dist(ot).mean.numpy()
            ex = obs["expert"]
            act = np.where(driver[:, None], ex[:, :5], np.clip(mu + rng.normal(0, args.noise, mu.shape), -1, 1))
            for k in KEYS:
                data[k].append(obs[k].copy())
            data["t"].append(ex[:, :5].copy())
            data["w"].append(ex[:, 5].copy())
            obs, rew, infos = venv.step(act.astype(np.float32), opts)
            for j, inf in enumerate(infos):
                if "episode" in inf:
                    e = inf["episode"]
                    (ep_exp if driver[j] else ep_pol).append((e["placed"] > 0 or (args.stage == 1 and e["success"]),
                                                             e["aligned"] > 0 or (args.stage == 1 and e["success"]),
                                                             e["grasps"] > 0, e.get("hangs", 0) > 0))
                    driver[j] = rng.random() < beta
        t_roll = time.time() - t0
        D = {k: np.concatenate(v[-(args.max_data // args.envs):]) for k, v in data.items()}
        for k in data:                                     # keep the window
            data[k] = data[k][-(args.max_data // args.envs):]
        n = len(D["t"])
        Dt = {k: torch.as_tensor(v).to(args.device) for k, v in D.items()}
        model.train()
        losses = []
        for _ in range(args.epochs):
            perm = torch.randperm(n, device=args.device)
            for idx in perm.split(1024):
                mu = model.dist({k: Dt[k][idx] for k in KEYS}).mean
                loss = bc_loss(mu, Dt["t"][idx], Dt["w"][idx])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.actor.parameters(), 1.0)
                opt.step()
                losses.append(loss.item())
        f = lambda L, i: float(np.mean([x[i] for x in L])) if L else None
        rec = {"it": it, "beta": beta, "data": n, "loss": float(np.mean(losses[-50:])), "roll_s": t_roll,
               "pol_eps": len(ep_pol), "pol_placed": f(ep_pol, 0), "pol_aligned": f(ep_pol, 1), "pol_grasp": f(ep_pol, 2),
               "pol_hang": f(ep_pol, 3), "exp_eps": len(ep_exp), "exp_placed": f(ep_exp, 0), "exp_aligned": f(ep_exp, 1),
               "exp_hang": f(ep_exp, 3)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
        a = dict(a0)
        a.update(name=args.name, block_steps=env_kwargs["block_steps"], calib_dz=args.calib_dz, grip=env_kwargs["grip"],
                 task=args.task, rand_cfg=args.rand_cfg, stage=args.stage, max_stage=args.stage)
        ck = {"model": {k: v.cpu() for k, v in model.state_dict().items()}, "stage": args.stage, "steps": it, "args": a, "dagger": vars(args)}
        torch.save(ck, out / "latest.pt")
        torch.save(ck, out / f"iter_{it:03d}.pt")
        if rec["pol_aligned"] is not None and rec["pol_eps"] >= 10 and rec["pol_aligned"] > best:
            best = rec["pol_aligned"]
            torch.save(ck, out / "best.pt")
        beta = max(args.beta_min, beta * args.beta_decay)
    venv.close()


if __name__ == "__main__":
    main()
