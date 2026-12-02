"""Stage 6 (build until nothing pickable is left, then home + hold) evaluation, per pickable-block count.

Drivers: the scripted expert (default) or a build student checkpoint (--student, scripts/build_dagger.py).
Per count n_pick (0..5, 0 included) it reports:
  stop_ok   episode ended in the done state with nothing pickable left (or the tower full) = env success
  complete  stop_ok AND every block pickable at the start ended in the tower
  premature done state while a pickable block was left
  timeout / collapse, mean blocks stacked, aligned share of placements, steps
Scenes come from randomization_v3 `build` (random prebuilt tower 0-4 and never-pickable blocks); --n-pre / --n-unpick
pin them.

  .venv/bin/python scripts/diag/eval_build.py --episodes 40 --out reports/build/expert.json
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from stacking import ROOT  # noqa: E402

ENV = dict(stage=6, obs_mode="state", task_cfg="task_v3", rand_cfg="randomization_v3", rand="full", calib_noise=True,
           servo="sysid", ctrl_i=0.3, grip="binary", block_steps=250, expert=True, expert_grasp=True, calib_dz=0.004)


def summarize(eps):
    f = lambda k: float(np.mean([e[k] for e in eps])) if eps else None
    placed = sum(e["placed"] for e in eps)
    return {"n": len(eps), "stop_ok": f("success"), "complete": f("complete"), "premature": f("premature"),
            "timeout": f("timeout"), "collapse": f("collapse"), "stacked": f("stacked"), "n_pick": f("n_pick"),
            "aligned_of_placed": (sum(e["aligned"] for e in eps) / placed) if placed else None, "steps": f("steps")}


def episode_record(ep):
    b = ep["build"]
    return {"success": float(ep["success"]), "premature": float(b["premature"]), "timeout": float(ep["timeout"]),
            "collapse": float(ep["collapse"]), "stacked": b["tower"] - b["n_pre"], "pick0": b["n_pick0"],
            "complete": float(ep["success"] and b["tower"] - b["n_pre"] >= b["n_pick"]), "n_pick": b["n_pick"], "placed": ep["placed"],
            "aligned": ep["aligned"], "steps": ep["steps"], "n_pre": b["n_pre"], "n_unpick": b["n_unpick"]}


def run_expert(args):
    from stacking.vecenv import SubprocVecEnv
    venv = SubprocVecEnv(args.envs, ENV, seed=args.seed)
    res = defaultdict(list)
    for n_pick in args.counts:
        before = sum(len(v) for v in res.values())
        opts = [{"n_pick": n_pick, "n_pre": None if args.n_pre < 0 else args.n_pre, "n_unpick": args.n_unpick}] * args.envs
        obs = venv.reset(opts)
        got = []
        while len(got) < args.episodes:
            obs, _, infos = venv.step(obs["expert"][:, :5].astype(np.float32), opts)
            for inf in infos:
                if "episode" in inf and len(got) < args.episodes:
                    got.append(episode_record(inf["episode"]))
        for e in got:                                  # grouped by the ACTUAL pickable count (caps, crowding)
            res[e["n_pick"]].append(e)
        print("asked", n_pick, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summarize(got).items()}), flush=True)
    venv.close()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=40, help="per block count")
    ap.add_argument("--counts", default="0,1,2,3,4,5")
    ap.add_argument("--envs", type=int, default=14)
    ap.add_argument("--n-pre", type=int, default=0, help="prebuilt tower levels; -1 = random (randomization build)")
    ap.add_argument("--n-unpick", type=int, default=None)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    args.counts = [int(c) for c in args.counts.split(",")]
    t0 = time.time()
    res = run_expert(args)
    allep = [e for v in res.values() for e in v]
    for k in sorted(res):
        print("count", k, json.dumps({kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in summarize(res[k]).items()}))
    out = {"driver": "expert", "env": ENV, "per_count": {k: summarize(v) for k, v in sorted(res.items())},
           "all": summarize(allep), "episodes": {k: v for k, v in res.items()}, "minutes": (time.time() - t0) / 60}
    print("all", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out["all"].items()}))
    if args.out:
        p = ROOT / args.out
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
