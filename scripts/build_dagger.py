"""DAgger for the stage-6 build student (stacking/temporal.py): camera-only, ~3 s history, stacks every pickable block
and stops by itself (home + hold) when none is left. Labels come straight from the Markov scripted expert
(stacking/expert.py, obs["expert"]) -- no intermediate state teacher.

Each iteration: all envs step --rollout times (per episode the expert drives with probability beta, decaying; else the
student, mean + small noise); every step goes into a per-env ring buffer (images fp16). Then --updates gradient steps
on windows of --win consecutive steps per env plus the 30 frames before them (each target sees exactly the history
the run-time TokenBuffer would: frames before its episode start are replaced by the episode's first frame).

  # GPU box (vast): Depth Anything on the GPU, two env groups pipelined
  python scripts/build_dagger.py --name build_s0 --envs 36 --groups 2 --da-trt --init runs/vast_s2v3/latest.pt
  # Mac smoke test
  .venv/bin/python scripts/build_dagger.py --name smoke_build --envs 4 --groups 1 --steps 2000 --buffer 4000
"""
import argparse
import json
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking import ROOT  # noqa: E402
from stacking.env import StackingEnv  # noqa: E402
from stacking.temporal import CONTEXT, StopRule, TemporalStudent, TokenBuffer  # noqa: E402

STORE = {"depth": np.float16, "wrist": np.float16, "proprio": np.float32, "cam": np.float32, "priv": np.float32,
         "wrist_label": np.float32, "build_label": np.float32, "aim_label": np.float32, "expert": np.float32}
ACT_KEYS = ("depth", "wrist", "proprio", "cam")
HOME_REL = torch.tensor([0.16 - 0.185, 0.10, 0.07])   # task_v3 build.home_tcp_m minus the nominal stack centre


def env_kwargs(args):
    return dict(stage=6, obs_mode="depth", viewpoint="wide", n_views=1, wrist=True, da=True, task_cfg="task_v3",
                rand_cfg="randomization_v3", rand="full", calib_noise=True, calib_dz=0.004, servo="sysid", ctrl_i=0.3,
                grip="binary", block_steps=250, expert=True, expert_grasp=True, wrist_camfx=args.wrist_camfx,
                wrist_size=args.wrist_size)


class Ring:
    """Per-env ring buffers indexed by each env's absolute step counter."""

    def __init__(self, n_env, cap, shapes):
        self.n, self.cap = n_env, cap
        self.data = {k: np.zeros((n_env, cap) + tuple(shapes[k]), STORE[k]) for k in STORE}
        self.ep_start = np.zeros((n_env, cap), np.int64)      # absolute index of the step's episode start
        self.t = np.zeros(n_env, np.int64)                    # next absolute index per env
        self.cur_start = np.zeros(n_env, np.int64)

    def add(self, envs, obs, new_episode):
        """obs: batch dict for `envs` (one step each). new_episode: bool per env, this step starts an episode."""
        for j, e in enumerate(envs):
            if new_episode[j]:
                self.cur_start[e] = self.t[e]
            s = self.t[e] % self.cap
            for k in STORE:
                self.data[k][e, s] = obs[k][j]
            self.ep_start[e, s] = self.cur_start[e]
            self.t[e] += 1

    def sample(self, B, L, rng):
        """B windows of L target steps: frame indices (B, CONTEXT - 1 + L) absolute and per-target context index
        (B, L, CONTEXT) into the window's frames."""
        n_ctx = CONTEXT - 1
        envs = rng.integers(0, self.n, B)
        lo = np.maximum(self.t[envs] - self.cap + n_ctx, n_ctx)   # oldest target-window start with intact context
        hi = self.t[envs] - L                                      # last start
        ok = hi >= lo
        if not ok.all():
            envs, lo, hi = envs[ok], lo[ok], hi[ok]
        t0 = lo + (rng.random(len(envs)) * (hi - lo + 1)).astype(np.int64)
        frames = t0[:, None] - n_ctx + np.arange(n_ctx + L)[None]                  # absolute, >= 0 by lo
        frames = np.maximum(frames, 0)
        tgt = t0[:, None] + np.arange(L)[None]                                      # (b, L) absolute
        st = self.ep_start[envs[:, None], tgt % self.cap]                           # episode start of each target
        k = tgt[:, :, None] - n_ctx + np.arange(CONTEXT)[None, None]               # (b, L, CONTEXT) absolute
        k = np.maximum(k, st[:, :, None])                                           # pad with the episode's first frame
        ctx_idx = k - (t0[:, None, None] - n_ctx)                                   # into the window frames
        return envs, frames, ctx_idx

    def gather(self, envs, frames, dev):
        s = frames % self.cap
        return {k: torch.as_tensor(self.data[k][envs[:, None], s]).to(dev).float() for k in STORE}


def bc_loss(mu, t, w):
    diff = mu - t
    diff = torch.where(((t >= 0.999) & (diff > 0)) | ((t <= -0.999) & (diff < 0)), torch.zeros_like(diff), diff)
    se = (diff ** 2).mean(-1)
    return (se * w).sum() / w.sum().clamp(min=1.0)


def train_step(model, opt, ring, args, rng, dev):
    envs, frames, ctx_idx = ring.sample(args.batch, args.win, rng)
    if len(envs) == 0:
        return None
    B, L, n_ctx = len(envs), args.win, CONTEXT - 1
    W = ring.gather(envs, frames, dev)
    flat = lambda x: x.reshape(B * x.shape[1], *x.shape[2:])
    # tokens of every window frame: the context-only frames without gradient
    pre = {k: flat(W[k][:, :n_ctx]) for k in ACT_KEYS}
    cur = {k: flat(W[k][:, n_ctx:]) for k in STORE}
    with torch.no_grad():
        t_pre = model.tokens(pre).reshape(B, n_ctx, -1)
    z, zw = model.latents(cur)
    t_cur = model.tokens(cur, z, zw).reshape(B, L, -1)
    tok = torch.cat([t_pre, t_cur], 1)                                        # (B, n_ctx + L, d)
    ci = torch.as_tensor(ctx_idx, device=dev)                                 # (B, L, CONTEXT)
    seq = torch.gather(tok[:, None].expand(-1, L, -1, -1), 2, ci[..., None].expand(-1, -1, -1, tok.shape[-1]))
    h = model.temporal(seq.reshape(B * L, CONTEXT, -1))[:, -1]                # (B*L, d)
    mu = model.act_from(h, t_cur.reshape(B * L, -1))
    ex = cur["expert"]
    w = ex[:, 5]
    if args.leave_home_weight != 1.0:
        # near home while a pickable block is left (build_label done = 0): the states where the student hesitated and
        # the 3 s hold ended the episode as a premature stop -- weight the expert's "leave home" labels up
        tcp = cur["proprio"][:, 6:9]                       # TCP - nominal stack centre (obs.build_proprio)
        near = (tcp - HOME_REL.to(tcp.device)).norm(dim=-1) < 0.04
        w = w * torch.where(near & (cur["build_label"][:, 0] < 0.5), args.leave_home_weight, 1.0)
    if args.stop_weight != 1.0:                            # done frames: the go-home labels matter less now
        done = (cur["build_label"][:, 0] > 0.5) & (cur["build_label"][:, 3] < 0.5)
        w = w * torch.where(done, args.stop_weight, 1.0)
    if args.close_weight != 1.0:                           # the expert closing on a block it is centred over
        w = w * torch.where(cur["aim_label"][:, 6] > 0.5, args.close_weight, 1.0)
    loss_bc = bc_loss(mu, ex[:, :5], w)
    aux = model.aux_losses(cur, z, zw, h.reshape(B, L, -1), cur["build_label"])
    aux["aim"] = model.aim_loss(h, t_cur.reshape(B * L, -1), cur["aim_label"])
    loss = loss_bc + args.aux_coef * (aux["geo"] + aux["wgeo"]) + args.build_coef * aux["build"] + args.aim_coef * aux["aim"]
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return {"bc": loss_bc.item(), **{k: v.item() for k, v in aux.items()}}


def episode_record(ep):
    b = ep["build"]
    return {"success": float(ep["success"]), "premature": float(b["premature"]), "timeout": float(ep["timeout"]),
            "collapse": float(ep["collapse"]), "stacked": b["tower"] - b["n_pre"], "n_pick": b["n_pick"],
            "complete": float(ep["success"] and b["tower"] - b["n_pre"] >= b["n_pick"]),
            "placed": ep["placed"], "aligned": ep["aligned"], "steps": ep["steps"]}


def summarize(eps):
    if not eps:
        return {}
    f = lambda k: float(np.mean([e[k] for e in eps]))
    placed = sum(e["placed"] for e in eps)
    out = {"n": len(eps), "stop_ok": f("success"), "complete": f("complete"), "premature": f("premature"),
           "timeout": f("timeout"), "collapse": f("collapse"), "stacked": f("stacked"),
           "aligned_of_placed": sum(e["aligned"] for e in eps) / placed if placed else None}
    by = defaultdict(list)
    for e in eps:
        by[min(e["n_pick"], 4)].append(e)
    for c, v in sorted(by.items()):
        out[f"c{c}_complete"] = float(np.mean([e["complete"] for e in v]))
        out[f"c{c}_n"] = len(v)
    return out


def load_init(model, path):
    sd = torch.load(path, map_location="cpu", weights_only=False)["model"]
    own = model.state_dict()
    if any(k.startswith("token.") for k in sd):            # a build-student checkpoint: everything that fits
        skip = [k for k in sd if k in own and own[k].shape != sd[k].shape]
        sd = {k: v for k, v in sd.items() if k not in skip}
        print("init (build student):", model.load_state_dict(sd, strict=False), "shape-skipped:", skip, flush=True)
        return
    keep = ("encoder.", "wrist_encoder.", "geo.", "wrist_geo.", "norms.proprio.", "norms.cam.", "norms.priv.")
    sub = {k: v for k, v in sd.items() if k.startswith(keep) and k in own and own[k].shape == v.shape}
    model.load_state_dict(sub, strict=False)
    print(f"init: {len(sub)} tensors (encoders, geometry heads, norms) from {path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--init", default="runs/vast_s2v3/latest.pt")
    ap.add_argument("--envs", type=int, default=36)
    ap.add_argument("--groups", type=int, default=2)
    ap.add_argument("--steps", type=float, default=1e7, help="env steps")
    ap.add_argument("--rollout", type=int, default=32, help="steps per env per iteration")
    ap.add_argument("--updates", type=int, default=8, help="gradient steps per iteration")
    ap.add_argument("--batch", type=int, default=32, help="windows per gradient step")
    ap.add_argument("--win", type=int, default=32, help="target steps per window")
    ap.add_argument("--buffer", type=int, default=150_000, help="steps kept (all envs)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-enc", type=float, default=5e-5, help="pretrained image encoders")
    ap.add_argument("--beta0", type=float, default=0.6, help="share of expert-driven episodes at the start")
    ap.add_argument("--beta-min", type=float, default=0.05)
    ap.add_argument("--beta-steps", type=float, default=3e6)
    ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("--near-start", type=float, default=0.0, help="share of episodes starting just off a pickable block")
    ap.add_argument("--hand-start", type=float, default=0.0, help="share of episodes starting with a block in the jaws")
    ap.add_argument("--curriculum", default=None,
                    help="JSON file re-read every iteration: {\"pick_probs\": [p0, p1, ...], \"stage\": k} (scripts/diag/build_curriculum.py)")
    ap.add_argument("--aux-coef", type=float, default=0.3)
    ap.add_argument("--aim-coef", type=float, default=0.5, help="aim head (offset to the expert's goal) loss weight")
    ap.add_argument("--close-weight", type=float, default=1.0, help="BC weight of the expert's close-on-block steps")
    ap.add_argument("--action-stop", action="store_true",
                    help="old behaviour: student-driven episodes stop when the action head goes home (default: build-head StopRule)")
    ap.add_argument("--stop-weight", type=float, default=0.3,
                    help="BC weight of done-state frames (nothing pickable left, nothing held): the StopRule owns stopping")
    ap.add_argument("--leave-home-weight", type=float, default=1.0,
                    help="BC weight of samples within 4 cm of home while a pickable block is left")
    ap.add_argument("--build-coef", type=float, default=0.3)
    ap.add_argument("--norm-steps", type=float, default=5e5, help="update input normalisers for this many steps")
    ap.add_argument("--da-px", type=int, default=196)
    ap.add_argument("--wrist-size", type=int, default=None, help="wrist input size (default = Kinect S, 96)")
    ap.add_argument("--da-wrist-px", type=int, default=None, help="Depth Anything input size for the wrist (default --da-px)")
    ap.add_argument("--da-trt", action="store_true")
    ap.add_argument("--da-coreml", action="store_true")
    ap.add_argument("--wrist-camfx", action="store_true", default=True)
    ap.add_argument("--no-wrist-camfx", dest="wrist_camfx", action="store_false")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ckpt-every", type=int, default=50)
    args = ap.parse_args()
    dev = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else
                                                     ("mps" if torch.backends.mps.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = ROOT / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    kw = env_kwargs(args)
    probe = StackingEnv(**kw, seed=args.seed)
    obs_space = probe.observation_space
    dims = {k: v.shape for k, v in obs_space.spaces.items()}
    S = probe.S
    del probe
    (out / "config.json").write_text(json.dumps({"args": vars(args), "env": kw, "device": dev,
                                                 "dims": {k: list(v) for k, v in dims.items()}}, indent=1))
    model = TemporalStudent(dims).to(dev)
    start_steps = 0
    if args.init:
        load_init(model, ROOT / args.init if not Path(args.init).is_absolute() else args.init)
        ck = torch.load(ROOT / args.init, map_location="cpu", weights_only=False)
        if "build" in ck:
            start_steps = int(ck.get("steps", 0))
    enc_p = [p for n, p in model.named_parameters() if n.startswith(("encoder.", "wrist_encoder."))]
    rest = [p for n, p in model.named_parameters() if not n.startswith(("encoder.", "wrist_encoder."))]
    opt = torch.optim.Adam([{"params": enc_p, "lr": args.lr_enc}, {"params": rest, "lr": args.lr}])

    from stacking.da_obs import DAProcessor
    from stacking.vecenv_shm import SharedVecEnv
    dap = DAProcessor(dev, px=args.da_px, S=S, trt=args.da_trt, coreml=args.da_coreml, wrist_px=args.da_wrist_px,
                      wrist_S=args.wrist_size)
    venv = SharedVecEnv(args.envs, kw, obs_space, seed=args.seed, groups=args.groups)
    gidx = venv.groups
    G = len(gidx)
    ring = Ring(args.envs, max(64, args.buffer // args.envs), {k: dims[k] for k in STORE})
    eopts = {"near_start_prob": args.near_start, "in_hand_start_prob": args.hand_start}
    obs = dap(venv.reset([eopts] * args.envs))
    gobs = [{k: v[idx] for k, v in obs.items()} for idx in gidx]
    buf = TokenBuffer(model, args.envs, dev)
    rule = None if args.action_stop else StopRule(args.envs)
    gate = [None] * args.envs
    new_ep = np.ones(args.envs, bool)
    driver = np.zeros(args.envs, bool)
    total = start_steps
    beta = lambda: max(args.beta_min, args.beta0 * max(0.0, 1.0 - total / args.beta_steps))
    driver[:] = rng.random(args.envs) < beta()
    stud_eps, exp_eps = deque(maxlen=300), deque(maxlen=300)
    log = open(out / "metrics.jsonl", "a")
    best, it, t_start = -1.0, 0, time.time()
    tm = defaultdict(float)

    def act(g):
        t_ = time.time()
        idx = gidx[g]
        o = gobs[g]
        ot = {k: torch.as_tensor(o[k], device=dev).float() for k in ACT_KEYS}
        if total < args.norm_steps:
            model.update_norms({k: torch.as_tensor(o[k], device=dev).float() for k in ("proprio", "cam", "priv")})
        sub = TokenBuffer.__new__(TokenBuffer)          # this group's slice of the token buffer
        sub.m, sub.n, sub.buf, sub.fresh = model, len(idx), buf.buf[idx], torch.as_tensor(new_ep[idx], device=dev)
        model.eval()
        mu = sub.act(ot).clamp(-1, 1).cpu().numpy()
        buf.buf[idx] = sub.buf
        if rule is not None:
            rule.reset(np.isin(np.arange(args.envs), idx[new_ep[idx]]))
        a = np.clip(mu + rng.normal(0, args.noise, mu.shape), -1, 1)
        if rule is not None:                           # build-head stop for the student-driven episodes
            a, g_ = rule.apply(idx, a, sub.build_probe().cpu().numpy(), o["proprio"])
            for j, e in enumerate(idx):
                gate[e] = None if driver[e] else g_[j]
        a = np.where(driver[idx][:, None], o["expert"][:, :5], a).astype(np.float32)
        ring.add(idx, o, new_ep[idx])
        new_ep[idx] = False
        tm["act"] += time.time() - t_
        return a

    def sopts(g):
        return [dict(eopts, done_gate=gate[e]) for e in gidx[g]] if rule is not None else [eopts] * len(gidx[g])

    def finish(g):
        nonlocal total
        t_ = time.time()
        nobs, rew, infos = venv.step_wait(g)
        tm["wait"] += time.time() - t_
        t_ = time.time()
        nobs = dap(nobs)
        tm["da"] += time.time() - t_
        idx = gidx[g]
        for j, inf in enumerate(infos):
            if "episode" in inf:
                e = idx[j]
                (exp_eps if driver[e] else stud_eps).append(episode_record(inf["episode"]))
                new_ep[e] = True
                driver[e] = rng.random() < beta()
        gobs[g] = nobs
        total += len(idx)

    cur_mtime, cj = None, {}
    while total < args.steps:
        if (out.parent / f"{args.name}.STOP").exists():   # curriculum controller gave up
            print("STOP file: ending the run", flush=True)
            break
        it += 1
        if args.curriculum and Path(args.curriculum).exists() and Path(args.curriculum).stat().st_mtime != cur_mtime:
            cur_mtime = Path(args.curriculum).stat().st_mtime
            try:
                cj = json.loads(Path(args.curriculum).read_text())
                eopts["pick_probs"] = cj["pick_probs"]
                print(f"== curriculum stage {cj.get('stage')} pick_probs {cj['pick_probs']} at {total} steps", flush=True)
            except Exception as ex:                    # half-written file: try again next iteration
                print("curriculum read failed:", ex, flush=True)
        t0 = time.time()
        model.eval()
        if G == 1:
            for _ in range(args.rollout):
                venv.step_async(0, act(0), sopts(0))
                finish(0)
        else:
            venv.step_async(0, act(0), sopts(0))
            for t in range(args.rollout):
                if t > 0:
                    finish(1)
                venv.step_async(1, act(1), sopts(1))
                finish(0)
                if t < args.rollout - 1:
                    venv.step_async(0, act(0), sopts(0))
            finish(1)
        t_roll = time.time() - t0
        model.train()
        t_u = time.time()
        losses = [train_step(model, opt, ring, args, rng, dev) for _ in range(args.updates)]
        losses = [l for l in losses if l]
        tm["update"] += time.time() - t_u
        rec = {"it": it, "steps": total, "beta": beta(), "cur_stage": (cj.get("stage") if args.curriculum and cur_mtime else None), "sps": args.rollout * args.envs / (time.time() - t0),
               "roll_s": t_roll, **{k: float(np.mean([l[k] for l in losses])) for k in (losses[0] if losses else {})},
               **{"stu_" + k: v for k, v in summarize(list(stud_eps)).items()},
               **{"exp_" + k: v for k, v in summarize(list(exp_eps)).items() if k in ("n", "stop_ok", "complete")},
               **{"t_" + k: v for k, v in tm.items()}}
        tm.clear()
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if it % 10 == 1:
            print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rec.items()
                              if not k.startswith("t_")}), flush=True)
        ck = None
        if it % args.ckpt_every == 0 or total >= args.steps:
            ck = {"model": model.state_dict(), "steps": total, "args": vars(args), "env": kw, "build": True,
                  "dims": {k: list(v) for k, v in dims.items()}}
            torch.save(ck, out / "latest.pt")
            torch.save(ck, out / f"ckpt_{total:09d}.pt")
        sc = rec.get("stu_complete")
        if sc is not None and len(stud_eps) >= 200 and sc > best:
            best = sc
            torch.save({"model": model.state_dict(), "steps": total, "args": vars(args), "env": kw, "build": True,
                        "dims": {k: list(v) for k, v in dims.items()}, "score": sc}, out / "best.pt")
    venv.close()
    print(f"done: {total} steps in {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
