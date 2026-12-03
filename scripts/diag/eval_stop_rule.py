"""Stop as classification (2026-12-03): the build student's build head (done / pickable left / holding) decides when
to stop instead of the action head.

  without rule: the student acts; the env's done state (home + hold 3 s) ends the episode as usual
  with rule:    the env's done state is suppressed (env.done_gate = False) until the rule fires: build head p(done) >
                --p-done AND p(holding) < 0.5 for --confirm steps. From then on a scripted go-home action (open jaws,
                rise clear of the tower first, servo to home from proprio -- deployable) replaces the student's
                actions and the env's 3 s hold ends the episode (scored as usual: premature if a pickable block is left).
Also reports the build head's done-classification on every from-home frame of the no-rule run (held-out: fresh
scenes), per block count. In-process envs (the rule needs to set an env attribute), same scenes for both conditions.

  HF_HUB_OFFLINE=1 .venv/bin/python scripts/diag/eval_stop_rule.py --ckpt runs/mac_build_s0/best_home_1p74M.pt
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
from stacking.env import StackingEnv  # noqa: E402
from stacking.temporal import TemporalStudent, TokenBuffer  # noqa: E402
from build_dagger import ACT_KEYS  # noqa: E402

HOME_REL = np.array([0.16 - 0.185, 0.10, 0.07])


def go_home(proprio):
    """Deployable go-home action from proprio only (controller-frame TCP rel. nominal stack centre, tool yaw)."""
    tcp = proprio[6:9]
    yaw = float(np.arctan2(proprio[11], proprio[12]))
    a = np.zeros(5, np.float32)
    d = HOME_REL - tcp
    if np.hypot(tcp[0], tcp[1]) < 0.07 and tcp[2] < 0.085:      # over / beside the tower: rise first
        d = np.array([0.0, 0.0, 0.095 - tcp[2]])
    a[:3] = np.clip(d / 0.01, -1, 1)
    a[3] = np.clip(-yaw / np.deg2rad(8.0), -1, 1)
    a[4] = 1.0
    return a


def run(cond, args, model, dap, dev, counts, frames_log):
    res = defaultdict(list)
    envs = [StackingEnv(**dict(args.kw, eval_mode=True), seed=0) for _ in range(args.envs)]
    for c in counts:
        jobs = list(range(args.episodes))
        while jobs:
            batch = [jobs.pop(0) for _ in range(min(len(jobs), args.envs))]
            n = len(batch)
            obs = []
            for j, k in enumerate(batch):
                o, _ = envs[j].reset(seed=10_000 * c + k + args.seed, options={"n_pick": c, "n_pre": 0})
                envs[j].done_gate = False if cond == "rule" else None
                obs.append(o)
            buf = TokenBuffer(model, n, dev)
            fired = np.zeros(n, bool)
            cnt = np.zeros(n, int)
            alive = np.ones(n, bool)
            while alive.any():
                ob = dap({k: np.stack([o[k] for o in obs]) for k in obs[0]})
                a = buf.act({k: torch.as_tensor(ob[k], device=dev).float() for k in ACT_KEYS}).clamp(-1, 1).cpu().numpy()
                pr = buf.build_probe().cpu().numpy()          # [p_done, level, left, p_hold]
                for j in range(n):
                    if not alive[j]:
                        continue
                    if cond == "none":
                        frames_log.append((c, float(pr[j, 0]), float(obs[j]["build_label"][0]), float(pr[j, 3]),
                                           float(obs[j]["build_label"][3])))
                    if cond == "rule":
                        ok = pr[j, 0] > args.p_done and pr[j, 3] < 0.5
                        cnt[j] = cnt[j] + 1 if ok else 0
                        if cnt[j] >= args.confirm and not fired[j]:
                            fired[j] = True
                            envs[j].done_gate = None
                        if fired[j]:
                            a[j] = go_home(ob["proprio"][j])
                    o, r, te, tr, info = envs[j].step(a[j])
                    obs[j] = o
                    if te or tr:
                        alive[j] = False
                        b, st = envs[j].build_summary(), info["episode_stats"]
                        res[c].append({"success": float(st.success), "premature": float(b["premature"]),
                                       "timeout": float(st.timeout), "collapse": float(st.collapse),
                                       "stacked": b["tower"] - b["n_pre"], "n_pick": b["n_pick"], "fired": float(fired[j]),
                                       "complete": float(st.success and b["tower"] - b["n_pre"] >= b["n_pick"])})
        f = lambda k: float(np.mean([e[k] for e in res[c]]))
        print(cond, "count", c, json.dumps({k: round(f(k), 3) for k in ("complete", "success", "premature", "timeout", "stacked", "fired")}), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/mac_build_s0/best_home_1p74M.pt")
    ap.add_argument("--episodes", type=int, default=16)
    ap.add_argument("--counts", default="0,1,2,3")
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--p-done", type=float, default=0.5)
    ap.add_argument("--confirm", type=int, default=5)
    ap.add_argument("--seed", type=int, default=999)
    ap.add_argument("--out", default="reports/build/stop_rule.json")
    args = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    ck = torch.load(ROOT / args.ckpt, map_location="cpu", weights_only=False)
    args.kw = dict(ck["env"])
    model = TemporalStudent({k: tuple(v) for k, v in ck["dims"].items()}, pretrained=False).to(dev).eval()
    model.load_state_dict(ck["model"])
    from stacking.da_obs import DAProcessor
    S = StackingEnv(**args.kw, seed=0).S
    dap = DAProcessor(dev, px=196, S=S, wrist_S=ck["args"].get("wrist_size"))
    counts = [int(x) for x in args.counts.split(",")]
    t0 = time.time()
    frames = []
    out = {"ckpt": args.ckpt, "p_done": args.p_done, "confirm": args.confirm}
    for cond in ("none", "rule"):
        r = run(cond, args, model, dap, dev, counts, frames)
        out[cond] = {c: {k: float(np.mean([e[k] for e in v])) for k in v[0]} for c, v in r.items()}
    # build-head done classification on the no-rule frames
    F = np.array(frames)
    cls = {}
    for c in counts + ["all"]:
        m = F[:, 0] == c if c != "all" else np.ones(len(F), bool)
        pred, lab = F[m, 1] > args.p_done, F[m, 2] > 0.5
        tp, fp, fn = int((pred & lab).sum()), int((pred & ~lab).sum()), int((~pred & lab).sum())
        cls[c] = {"frames": int(m.sum()), "done_frac": float(lab.mean()), "precision": tp / max(1, tp + fp),
                  "recall": tp / max(1, tp + fn), "acc": float((pred == lab).mean()),
                  "hold_acc": float(((F[m, 3] > 0.5) == (F[m, 4] > 0.5)).mean())}
        print("head", c, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in cls[c].items()}), flush=True)
    out["head"] = cls
    out["minutes"] = (time.time() - t0) / 60
    (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / args.out).write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
