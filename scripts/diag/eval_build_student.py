"""Stage-6 build student evaluation in sim (deterministic: mean action, no expert driving), per pickable-block count.

Same scenes and metrics as scripts/diag/eval_build.py (the expert): stop_ok, complete, premature, timeout, collapse.
Runs the student exactly as on the robot: one TokenBuffer per env, reset at each episode start.

  HF_HUB_OFFLINE=1 .venv/bin/python scripts/diag/eval_build_student.py --ckpt runs/mac_build_s0/latest.pt \
      --episodes 20 --out reports/build/student_mac_s0_0p5M.json
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stacking import ROOT  # noqa: E402
from stacking.temporal import StopRule, TemporalStudent, TokenBuffer  # noqa: E402
from build_dagger import ACT_KEYS, episode_record  # noqa: E402
from eval_build import summarize  # noqa: E402  (same directory)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--episodes", type=int, default=20, help="per requested block count")
    ap.add_argument("--counts", default="0,1,2,3,4")
    ap.add_argument("--envs", type=int, default=6)
    ap.add_argument("--n-pre", type=int, default=0, help="-1 = random prebuilt tower")
    ap.add_argument("--seed", type=int, default=321)
    ap.add_argument("--da-px", type=int, default=196)
    ap.add_argument("--out", default=None)
    ap.add_argument("--stop-clf", default=None, help="StopClassifier checkpoint (scripts/stop_classifier.py): it gives p(done) "
                    "for the StopRule instead of the build head (holding still from the build head)")
    ap.add_argument("--stop-thr", type=float, default=None, help="p(done) threshold for --stop-clf (default: its calibrated one)")
    ap.add_argument("--action-stop", action="store_true",
                    help="old behaviour: the action head decides when to stop (default: build-head StopRule)")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(ROOT / args.ckpt, map_location="cpu", weights_only=False)
    kw = dict(ck["env"])
    kw["eval_mode"] = True
    dims = {k: tuple(v) for k, v in ck["dims"].items()}
    model = TemporalStudent(dims, pretrained=False).to(dev).eval()
    model.load_state_dict(ck["model"])
    from stacking.da_obs import DAProcessor
    from stacking.env import StackingEnv
    from stacking.vecenv_shm import SharedVecEnv
    probe = StackingEnv(**kw, seed=0)
    clf = None
    if args.stop_clf:
        from stop_classifier import StopBuffer, StopClassifier
        cc = torch.load(ROOT / args.stop_clf, map_location="cpu", weights_only=False)
        clf = StopClassifier({k: tuple(v) for k, v in cc["dims"].items()}).to(dev).eval()
        clf.load_state_dict(cc["model"])
        clf_thr = args.stop_thr if args.stop_thr is not None else cc["threshold"]
    a_ = ck.get("args", {})
    dap = DAProcessor(dev, px=args.da_px, S=probe.S, wrist_px=a_.get("da_wrist_px"), wrist_S=a_.get("wrist_size"))
    venv = SharedVecEnv(args.envs, kw, probe.observation_space, seed=args.seed, groups=1)
    del probe
    t0 = time.time()
    res = defaultdict(list)
    for c in [int(x) for x in args.counts.split(",")]:
        opts = [{"n_pick": c, "n_pre": None if args.n_pre < 0 else args.n_pre}] * args.envs
        obs = dap(venv.reset(opts))
        buf = TokenBuffer(model, args.envs, dev)
        rule = None if args.action_stop else StopRule(args.envs, p_done=clf_thr if clf is not None else 0.5)
        cbuf = StopBuffer(clf, args.envs, dev) if clf is not None else None
        got = []
        while len(got) < args.episodes:
            a = buf.act({k: torch.as_tensor(obs[k], device=dev).float() for k in ACT_KEYS}).clamp(-1, 1).cpu().numpy()
            sopts = opts
            if rule is not None:
                probe = buf.build_probe().cpu().numpy()
                if cbuf is not None:
                    probe[:, 0] = cbuf.prob({k: torch.as_tensor(obs[k], device=dev).float() for k in ACT_KEYS}).cpu().numpy()
                a, gate = rule(a, probe, obs["proprio"])
                sopts = [dict(o_, done_gate=g) for o_, g in zip(opts, gate)]
            venv.step_async(0, a.astype(np.float32), sopts)
            obs, _, infos = venv.step_wait(0)
            obs = dap(obs)
            done = np.array(["episode" in i for i in infos])
            for inf in infos:
                if "episode" in inf and len(got) < args.episodes:
                    got.append(episode_record(inf["episode"]))
            buf.reset(done)
            if rule is not None:
                rule.reset(done)
            if cbuf is not None:
                cbuf.reset(done)
        for e in got:
            res[e["n_pick"]].append(e)
        print("asked", c, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in summarize(got).items()}), flush=True)
    venv.close()
    allep = [e for v in res.values() for e in v]
    for k in sorted(res):
        print("count", k, json.dumps({kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in summarize(res[k]).items()}))
    out = {"driver": "student", "stop": "action" if args.action_stop else ("classifier_rule" if args.stop_clf else "build_head_rule"), "ckpt": args.ckpt, "steps": ck.get("steps"), "per_count": {k: summarize(v) for k, v in sorted(res.items())},
           "all": summarize(allep), "minutes": (time.time() - t0) / 60}
    print("all", json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out["all"].items()}))
    if args.out:
        p = ROOT / args.out
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
