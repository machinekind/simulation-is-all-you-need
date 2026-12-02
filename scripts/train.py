"""Train PPO on the stacking curriculum.

  # privileged-state diagnostic (never deployed)
  .venv/bin/python scripts/train.py --obs state --rand full --name diag_state --steps 3e6
  # depth actor, asymmetric privileged critic
  .venv/bin/python scripts/train.py --obs depth --rand full --name depth_full_s0 --seed 0 --steps 2e7

Depth mode renders with OpenGL (CGL on macOS): run outside any sandbox that blocks the GPU.
Writes runs/<name>/: config snapshot, metrics.jsonl, TensorBoard events, checkpoints.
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
from stacking.config import load  # noqa: E402
from stacking.env import StackingEnv  # noqa: E402
from stacking.ppo import PPO, ActorCritic  # noqa: E402
from stacking.vecenv import SubprocVecEnv  # noqa: E402

PROMOTE = {1: 0.8, 2: 0.7, 3: 0.6, 4: 0.5}   # success rate over the last 200 episodes to advance


def to_t(obs, dev):
    return {k: torch.as_tensor(v, device=dev) for k, v in obs.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obs", default="state", choices=["state", "depth"])
    ap.add_argument("--rand", default="full", choices=["none", "scene_sensor", "full"])
    ap.add_argument("--channels", default="depth_mask")
    ap.add_argument("--viewpoint", default="fixed", choices=["fixed", "wide"])
    ap.add_argument("--views", type=int, default=1, help="cameras per state (2 = multi-view losses)")
    ap.add_argument("--wrist", action="store_true", help="add the randomized gripper camera (normalised monocular depth)")
    ap.add_argument("--enc", default="cnn", choices=["cnn", "r18s"], help="image encoders: small CNN or ImageNet ResNet-18 up to layer2")
    ap.add_argument("--aux", default="v1", choices=["v1", "v2"], help="v2: visible-geometry head with camera info + wrist head")
    ap.add_argument("--pretrained-enc", default=None, help="checkpoint from scripts/pretrain_encoders.py (encoders, geometry heads, norms)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--rollout", type=int, default=64)
    ap.add_argument("--steps", type=float, default=2e6)
    ap.add_argument("--stage", type=int, default=1, help="starting curriculum stage")
    ap.add_argument("--max-stage", type=int, default=5)
    ap.add_argument("--replay", type=float, default=0.2, help="share of episodes drawn from earlier stages")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-final", type=float, default=None, help="linearly anneal the learning rate to this value")
    ap.add_argument("--target-kl", type=float, default=0.03)
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--init", default=None, help="checkpoint to start from")
    ap.add_argument("--servo", default="legacy", choices=["legacy", "sysid"],
                    help="sysid: identified STS3215 command path + randomisation (stacking/servo.py)")
    ap.add_argument("--scale-grip-out", type=float, default=None,
                    help="with --init: multiply the actor's gripper output (last layer row 4) by this factor. A stage-1 "
                         "policy saturates it (~-3.7 while holding, clipped to -1), so exploration never opens the "
                         "gripper; 0.25 brings it back into [-1, 1] with the same open/closed meaning")
    ap.add_argument("--dial-metric", default="success", choices=["success", "placed"],
                    help="what the curriculum dials (fade -> viewpoint -> reverse-start radius) grow on: aligned success "
                         "or any stable placement (aligned success can stay far below --grow-at while placing works)")
    ap.add_argument("--bc-expert", action="store_true",
                    help="imitate the scripted privileged expert (stacking/expert.py) while it carries / places; "
                         "weight --bc-coef annealed to --bc-final over --bc-anneal steps")
    ap.add_argument("--timeout-penalty", type=float, default=0.0,
                    help="reward when a place-stage episode times out with nothing placed (e.g. 3)")
    ap.add_argument("--calib-dz", type=float, default=0.03,
                    help="calib-noise frame height error (+- m); 0.004 ~ residual after a hardware touch-off")
    ap.add_argument("--bc-grasp", action="store_true", help="also imitate the expert's approach / grasp")
    ap.add_argument("--block-steps", type=int, default=None, help="per-block episode budget (task default 120)")
    ap.add_argument("--grip", choices=["absolute", "binary"], default="absolute",
                    help="binary: gripper output > 0 opens, otherwise a fixed firm squeeze (no in-between)")
    ap.add_argument("--max-std", default=None,
                    help="cap on the exploration noise std per action dim, e.g. 0.15,0.15,0.15,0.2,0.3 (x,y,z,yaw,grip)")
    ap.add_argument("--ctrl-i", type=float, default=0.0,
                    help="integral joint-goal correction gain in the controller (CartesianController.i_gain), sim + robot")
    ap.add_argument("--hist", type=int, default=0, help="motion-history steps in the actor input (obs.History)")
    ap.add_argument("--da", action="store_true",
                    help="Depth-Anything pipeline: env renders RGB + measured Kinect gaps; frozen Depth Anything V2 "
                         "(stacking/da_obs.py, GPU) makes the wrist input and fills Kinect holes -- as on the robot")
    ap.add_argument("--full-lift-horizon", action="store_true", help="stage 1 episodes get 12 s instead of 6 s")
    ap.add_argument("--calib-noise", action="store_true",
                    help="per-episode joint calibration offsets (+-4 deg) and base-height offset (+-3 cm) in the robot's "
                         "self-model (proprio + controller), physics unchanged")
    ap.add_argument("--da-px", type=int, default=266, help="Depth Anything input size (must match the robot)")
    ap.add_argument("--minibatches", type=int, default=8, help="PPO minibatches per epoch (scale with --envs)")
    ap.add_argument("--da-trt", action="store_true", help="TensorRT fp16 engines for Depth Anything (CUDA, torch_tensorrt)")
    ap.add_argument("--groups", type=int, default=1,
                    help="2 = shared-memory vec env in two alternating halves: one half simulates while the GPU runs "
                         "Depth Anything + the policy on the other (use with ~2x the envs)")
    ap.add_argument("--da-compile", action="store_true", help="torch.compile Depth Anything (CUDA)")
    ap.add_argument("--da-coreml", action="store_true", help="Mac: Core ML programs for Depth Anything (scripts/diag/da_coreml.py)")
    ap.add_argument("--da-wrist-px", type=int, default=None, help="wrist Depth Anything input size (default = --da-px)")
    ap.add_argument("--init-heads", default=None,
                    help="reuse actor/critic/log_std/normalisers of another run (any encoder type); encoders come from "
                         "--pretrained-enc or start fresh")
    ap.add_argument("--reset-critic", action="store_true", help="re-initialise the critic when loading --init")
    ap.add_argument("--teacher", default=None, help="privileged state-policy checkpoint: adds an action-matching loss")
    ap.add_argument("--bc-coef", type=float, default=1.0, help="initial teacher-matching weight")
    ap.add_argument("--bc-final", type=float, default=0.05, help="weight after --bc-anneal steps")
    ap.add_argument("--bc-anneal", type=float, default=1e7)
    ap.add_argument("--floor-place-prob", type=float, default=0.0, help="stage 2: share of episodes placing on the empty stack spot (tower level 0)")
    ap.add_argument("--wrist-camfx", action="store_true",
                    help="da mode: real wrist-camera degradations (blur, noise, exposure, white balance, JPEG) on the wrist RGB")
    ap.add_argument("--pg-coef", type=float, default=1.0,
                    help="policy-gradient weight; 0 = pure distillation from --teacher (DAgger: student drives, teacher labels)")
    ap.add_argument("--beta0", type=float, default=0.0,
                    help="with --teacher: share of episodes the TEACHER drives at the start (labels are always the teacher's)")
    ap.add_argument("--beta-steps", type=float, default=1e6, help="linear decay of --beta0 to 0 over this many steps")
    ap.add_argument("--reverse-prob", type=float, default=0.5, help="stage>=2: share of episodes starting in hand near the target")
    ap.add_argument("--reverse-r0", type=float, default=0.01, help="initial reverse-curriculum radius (m)")
    ap.add_argument("--vp-scale0", type=float, default=1.0,
                    help="wide viewpoints: initial fraction of the viewpoint ranges around the curriculum centre (1 = full)")
    ap.add_argument("--vp-step", type=float, default=0.1)
    ap.add_argument("--priv-fade", action="store_true",
                    help="depth actor also sees the block state, which fades out (noise + blanking) as it succeeds")
    ap.add_argument("--fade0", type=float, default=0.0, help="initial fade level (1 = block state always blanked)")
    ap.add_argument("--fade-step", type=float, default=0.05)
    ap.add_argument("--grow-at", type=float, default=0.6,
                    help="current-stage success (last 100 episodes) that turns the next curriculum dial one notch; "
                         "one dial at a time, in order: block-state fade -> viewpoint range -> reverse-start radius")
    ap.add_argument("--reverse-max", type=float, default=0.15)
    ap.add_argument("--reverse-step", type=float, default=0.01)
    ap.add_argument("--task", default="task_v1", help="task config (config/<name>.yaml); task_v2 = wider region + grasp terms")
    ap.add_argument("--rand-cfg", default="randomization_v1", help="randomization config; randomization_v2 = loose blocks")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ckpt-every", type=int, default=50)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device != "auto":
        dev = args.device
    elif torch.cuda.is_available():
        dev = "cuda"
    else:
        dev = "mps" if torch.backends.mps.is_available() and args.obs == "depth" else "cpu"
    out = ROOT / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    env_kwargs = dict(stage=args.stage, obs_mode=args.obs, rand=args.rand, channels=args.channels,
                      viewpoint=args.viewpoint, n_views=args.views, wrist=args.wrist, da=args.da,
                      full_lift_horizon=args.full_lift_horizon, calib_noise=args.calib_noise,
                      servo=args.servo, hist=args.hist, ctrl_i=args.ctrl_i, grip=args.grip,
                      block_steps=args.block_steps, expert=args.bc_expert,
                      expert_grasp=args.bc_grasp, timeout_penalty=args.timeout_penalty,
                      calib_dz=args.calib_dz, wrist_camfx=args.wrist_camfx, floor_place_prob=args.floor_place_prob,
                      task_cfg=args.task, rand_cfg=args.rand_cfg)
    probe = StackingEnv(**env_kwargs, seed=args.seed)
    snapshot = {"args": vars(args), "device": dev, "task": load(args.task), "randomization": load(args.rand_cfg),
                "preprocess": probe.pre.settings(), "camera_roi": list(probe.cam_nom.roi),
                "torch": torch.__version__, "mujoco": __import__("mujoco").__version__}
    (out / "config.json").write_text(json.dumps(snapshot, indent=1, default=str))

    model = ActorCritic(probe.observation_space, 5, args.obs, priv_fade=args.priv_fade, enc=args.enc, aux=args.aux)
    if args.init_heads:                                  # policy/value heads only; shapes must match, encoders skipped
        hk = torch.load(args.init_heads, map_location="cpu", weights_only=False)["model"]
        own = model.state_dict()
        sd = {k: v for k, v in hk.items() if not k.startswith(("encoder.", "wrist_encoder.", "geo.", "wrist_geo."))
              and k in own and own[k].shape == v.shape}
        model.load_state_dict(sd, strict=False)
        if "actor.0.weight" in sd and args.obs == "depth":   # old weights read the OLD encoders' features: zero them
            v = sum(probe.observation_space[k].shape[0] for k in model.actor_vec_keys)
            n_img = 256 * (1 + int(model.has_wrist))       # so the policy starts as before minus the images, then
            with torch.no_grad():                          # learns to read the new (pretrained) image features
                model.actor[0].weight[:, v:v + n_img] = 0
        print(f"reused {len(sd)} head tensors from {args.init_heads}", flush=True)
    if args.pretrained_enc:
        pk = torch.load(args.pretrained_enc, map_location="cpu", weights_only=False)["model"]
        keep = ("encoder.", "wrist_encoder.", "geo.", "wrist_geo.", "norms.cam.", "norms.priv.")
        sd = {k: v for k, v in pk.items() if k.startswith(keep)}
        missing = model.load_state_dict(sd, strict=False)
        print(f"loaded {len(sd)} pretrained tensors from {args.pretrained_enc}", flush=True)
    stage = args.stage
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        sd = ck["model"]
        if args.reset_critic:                            # keep actor + normalisers, fresh value function
            sd = {k: v for k, v in sd.items() if not k.startswith("critic.")}
        own = model.state_dict()
        extra = [k for k in sd if k not in own and k.startswith("norms.cam_b.")]   # 2-view checkpoint -> 1-view
        sd = {k: v for k, v in sd.items() if k not in extra}                        # model (alias of norms.cam)
        for k in ("actor.0.weight", "critic.0.weight"):  # new inputs (motion history) appended last: zero columns
            if k in sd and k in own and sd[k].shape != own[k].shape and sd[k].shape[0] == own[k].shape[0]:
                w = torch.zeros_like(own[k])
                w[:, :sd[k].shape[1]] = sd[k]
                sd[k] = w
                print(f"init: {k} {tuple(ck['model'][k].shape)} -> {tuple(w.shape)} (new inputs start at 0)", flush=True)
        res = model.load_state_dict(sd, strict=False)
        bad = [k for k in res.missing_keys if not k.startswith("norms.hist.") and not
               (args.reset_critic and k.startswith("critic."))] + list(res.unexpected_keys)
        if bad:
            raise SystemExit(f"init: incompatible checkpoint, keys {bad[:8]}")
        stage = max(stage, ck.get("stage", stage))
        if args.scale_grip_out is not None:
            with torch.no_grad():
                last = model.actor[-1]
                last.weight[4] *= args.scale_grip_out
                last.bias[4] *= args.scale_grip_out
            print(f"init: gripper output scaled by {args.scale_grip_out}", flush=True)
    ppo = PPO(model, lr=args.lr, ent_coef=args.ent, target_kl=args.target_kl, device=dev, minibatches=args.minibatches)
    if args.teacher and args.pg_coef == 0:
        # pure distillation: the critic is unused, and on task_v3's penalty-heavy returns its loss (10-50) took the
        # whole shared grad-norm budget (max_grad 0.5), scaling the BC gradient to ~0 -> the student never fit
        ppo.vf = 0.0
        print("pure distillation: value loss disabled", flush=True)
    ppo.pg_coef = args.pg_coef
    if args.max_std:
        cap = [float(v) for v in args.max_std.split(",")]
        ppo.max_log_std = torch.log(torch.tensor(cap, dtype=torch.float32, device=dev))
        ppo.clamp_std()
        print("exploration std capped at", cap, "-> now", model.log_std.detach().exp().cpu().numpy().round(3), flush=True)
    best_score = -1.0
    probe_S = probe.S
    obs_space = probe.observation_space
    del probe

    teacher = None
    if args.teacher:                      # privileged teacher: reads only proprio, goal, priv (all in obs)
        tkw = {k: v for k, v in env_kwargs.items() if k not in ("obs_mode", "wrist", "da", "n_views", "viewpoint", "hist")}
        tprobe = StackingEnv(**{**tkw, "obs_mode": "state"})
        teacher = ActorCritic(tprobe.observation_space, 5, "state").to(dev)
        teacher.load_state_dict(torch.load(args.teacher, map_location="cpu", weights_only=False)["model"])
        print(f"teacher {args.teacher} loaded (beta0 {args.beta0}, pg_coef {args.pg_coef})", flush=True)
        teacher.eval()
        del tprobe
    if args.groups > 1:
        from stacking.vecenv_shm import SharedVecEnv
        venv = SharedVecEnv(args.envs, env_kwargs, obs_space, seed=args.seed, groups=args.groups)
    else:
        venv = SubprocVecEnv(args.envs, env_kwargs, seed=args.seed)
    rng = np.random.default_rng(args.seed)

    rev_r = {"r": args.reverse_r0}
    vp = {"s": args.vp_scale0}
    fade = {"l": args.fade0 if model.priv_fade else 1.0}
    dial_hist = deque(maxlen=100)           # current-stage success since the last dial change
    blank_hist = deque(maxlen=200)          # success of episodes with the block state blanked (= deployable)
    keep = np.ones(args.envs, bool)         # per env: block state shown this episode
    driver = np.zeros(args.envs, bool)      # per env: the teacher drives this episode (DAgger beta mixing)
    tot = {"n": 0}

    def resample_driver(mask):
        if teacher is None or args.beta0 <= 0:
            return
        beta = args.beta0 * max(0.0, 1.0 - tot["n"] / args.beta_steps)
        driver[mask] = rng.random(int(mask.sum())) < beta

    def resample_keep(mask):
        keep[mask] = rng.random(int(mask.sum())) >= fade["l"]

    def stage_opts(n=None):
        o = []
        for _ in range(args.envs if n is None else n):
            # replay earlier stages, but never stage 1 once promoted: its observations are identical to stage 2
            # while its success (lift and HOLD) contradicts what stage 2 needs (carry and release)
            s = stage if (stage <= 2 or rng.random() > args.replay) else int(rng.integers(2, stage))
            o.append({"stage": s, "reverse_radius": rev_r["r"], "reverse_prob": args.reverse_prob, "vp_scale": vp["s"]})
        return o

    dap = None
    if args.da:
        from stacking.da_obs import DAProcessor
        dap = DAProcessor(dev, px=args.da_px, S=probe_S, wrist_px=args.da_wrist_px, compile=args.da_compile, trt=args.da_trt, coreml=args.da_coreml)
    obs = venv.reset(stage_opts())
    if dap is not None:
        obs = dap(obs)
    resample_keep(np.ones(args.envs, bool))
    resample_driver(np.ones(args.envs, bool))
    gidx = venv.groups if args.groups > 1 else [np.arange(args.envs)]
    G = len(gidx)
    gobs = [{k: v_[idx] for k, v_ in obs.items()} for idx in gidx]

    tm = defaultdict(float)                 # wall time per phase of the rollout (main thread), logged as t_*

    def prep(nobs, infos):
        """Depth Anything on new observations and on the final observations of finished episodes."""
        t_ = time.time()
        try:
            return _prep(nobs, infos)
        finally:
            tm["da"] += time.time() - t_

    def _prep(nobs, infos):
        # final observations only bootstrap the critic, which reads proprio / goal / priv (no images): no
        # Depth Anything pass for them (was a second, batch-of-1..3 network call on ~25% of steps)
        if dap is None:
            return nobs, infos
        return dap(nobs), infos

    def act_on(o, idx):
        t_ = time.time()
        try:
            return _act_on(o, idx)
        finally:
            tm["act"] += time.time() - t_

    def _act_on(o, idx):
        ot = to_t(o, dev)
        model.update_norms(ot)
        if model.priv_fade:
            ot["pf"] = model.make_pf(ot["priv"], fade["l"], torch.as_tensor(keep[idx], device=dev))
        a, logp, v = model.act(ot)
        dr = torch.as_tensor(driver[idx], device=dev)
        if teacher is not None and bool(dr.any()):
            with torch.no_grad():
                ta = teacher.dist({"proprio": ot["proprio"], "goal": ot.get("goal_true", ot["goal"]),
                                   "priv": ot["priv"]}).mean.clamp(-1, 1)
            a = torch.where(dr[:, None], ta, a)
        return ot, a, logp, v

    def record(b, cur, nobs, rew, infos, idx):
        t_ = time.time()
        try:
            return _record(b, cur, nobs, rew, infos, idx)
        finally:
            tm["rec"] += time.time() - t_

    def _record(b, cur, nobs, rew, infos, idx):
        ot, a, logp, v = cur
        term = np.array([i["terminated"] for i in infos], np.float32)
        bound = np.array([i["terminated"] or i["truncated"] for i in infos], np.float32)
        nxt = {k: nobs[k].copy() for k in model.critic_keys}   # bootstrap: V(next obs), or V(final obs) if finished
        for j, inf in enumerate(infos):
            if "final_obs" in inf:
                for k in nxt:
                    nxt[k][j] = inf["final_obs"][k]
            if "episode" in inf:
                e = inf["episode"]
                if driver[idx[j]]:              # teacher-driven: not the student's performance
                    tdrv_hist.append(float(e["aligned"] > 0))
                    continue
                hist[e["stage"]].append(float(e["success"]))
                placed_hist[e["stage"]].append(float(e["placed"] > 0))
                if e["stage"] == stage:
                    dial_hist.append(float(e["success"]) if args.dial_metric == "success" else float(e["placed"] > 0))
                    if not keep[idx[j]]:
                        blank_hist.append(float(e["success"]))
                ep_hist.append(e)
        m = np.zeros(args.envs, bool); m[idx[bound > 0]] = True
        resample_keep(m)
        resample_driver(m)
        with torch.no_grad():
            nv = model.value(to_t(nxt, dev))
        for k, v_ in ot.items():
            b["obs_" + k].append(v_)
        if teacher is not None:
            with torch.no_grad():
                b["tmu"].append(teacher.dist({"proprio": ot["proprio"], "goal": ot.get("goal_true", ot["goal"]),
                                              "priv": ot["priv"]}).mean.clamp(-1, 1))
        b["act"].append(a); b["logp"].append(logp); b["val"].append(v)
        b["rew"].append(torch.as_tensor(rew, device=dev)); b["nval"].append(nv)
        b["term"].append(torch.as_tensor(term, device=dev)); b["bound"].append(torch.as_tensor(bound, device=dev))
    writer = None
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(out / "tb"))
    except Exception:
        pass
    log = open(out / "metrics.jsonl", "a")
    hist = defaultdict(lambda: deque(maxlen=200))
    placed_hist = defaultdict(lambda: deque(maxlen=200))
    ep_hist = deque(maxlen=200)
    tdrv_hist = deque(maxlen=200)
    total, it, t_start = 0, 0, time.time()
    T, N = args.rollout, args.envs
    while total < args.steps:
        it += 1
        t0 = time.time()
        gbuf = [defaultdict(list) for _ in range(G)]
        if G == 1:
            for t in range(T):
                cur = act_on(gobs[0], gidx[0])
                nobs, rew, infos = venv.step(cur[1].cpu().numpy(), stage_opts())
                nobs, infos = prep(nobs, infos)
                record(gbuf[0], cur, nobs, rew, infos, gidx[0])
                gobs[0] = nobs
        else:
            # pipelined: while one group simulates, the GPU processes the other (Depth Anything + policy)
            cur = [None] * G

            def launch(g):
                cur[g] = act_on(gobs[g], gidx[g])
                venv.step_async(g, cur[g][1].cpu().numpy(), stage_opts(len(gidx[g])))

            def finish(g):
                t_ = time.time()
                nobs, rew, infos = venv.step_wait(g)
                tm["wait"] += time.time() - t_
                nobs, infos = prep(nobs, infos)
                record(gbuf[g], cur[g], nobs, rew, infos, gidx[g])
                gobs[g] = nobs
            launch(0)
            for t in range(T):
                if t > 0:
                    finish(1)                  # group 1, step t-1 (group 0 simulating)
                launch(1)                      # group 1, step t
                finish(0)                      # group 0, step t   (group 1 simulating)
                if t < T - 1:
                    launch(0)                  # group 0, step t+1
            finish(1)
        buf = {k: [torch.cat([gbuf[g][k][t] for g in range(G)]) for t in range(T)] for k in gbuf[0]}
        t_roll = time.time() - t0
        st = {k: torch.stack(v_) for k, v_ in buf.items()}
        adv, ret = ppo.gae(st["rew"], st["val"], st["nval"], st["term"], st["bound"])
        flat = lambda x: x.reshape(T * N, *x.shape[2:])
        batch = {"obs": {k[4:]: flat(v_) for k, v_ in st.items() if k.startswith("obs_")},
                 "act": flat(st["act"]), "logp": flat(st["logp"]), "adv": flat(adv), "ret": flat(ret)}
        if args.bc_expert:
            ex = batch["obs"]["expert"]
            batch["teacher_mu"], batch["teacher_mask"] = ex[:, :5], ex[:, 5]
            frac = min(1.0, total / args.bc_anneal)
            ppo.bc_coef = args.bc_coef * (args.bc_final / args.bc_coef) ** frac
        if teacher is not None:
            batch["teacher_mu"] = flat(st["tmu"]).clamp(-1, 1)   # executed range: a saturated teacher output (e.g. -3.7)
                                                                 # must not drag the student out of [-1, 1] again
            frac = min(1.0, total / args.bc_anneal)
            ppo.bc_coef = args.bc_coef * (args.bc_final / args.bc_coef) ** frac   # geometric decay
        if args.lr_final is not None:                    # linear learning-rate annealing
            frac = min(1.0, total / args.steps)
            for g_ in ppo.opt.param_groups:
                g_["lr"] = args.lr + frac * (args.lr_final - args.lr)
        t_u = time.time()
        upd = ppo.update(batch)
        tm["update"] = time.time() - t_u
        total += T * N
        tot["n"] = total
        # curriculum
        sr = {s: float(np.mean(h)) for s, h in hist.items() if len(h) >= 50}
        pr = float(np.mean(placed_hist[stage])) if len(placed_hist[stage]) >= 100 else 0.0
        # one dial at a time, gated on real (aligned, stable) success; hold while success is below --grow-at
        if len(dial_hist) >= 100 and np.mean(dial_hist) >= args.grow_at:
            if fade["l"] < 1.0:
                fade["l"] = min(1.0, round(fade["l"] + args.fade_step, 4))
                print(f"== block-state fade -> {fade['l']:.2f} at {total} steps", flush=True)
            elif vp["s"] < 1.0:
                vp["s"] = min(1.0, round(vp["s"] + args.vp_step, 4))
                print(f"== viewpoint range widened to {vp['s']:.2f} at {total} steps", flush=True)
            elif stage >= 2 and rev_r["r"] < args.reverse_max:
                rev_r["r"] = min(args.reverse_max, round(rev_r["r"] + args.reverse_step, 4))
                print(f"== reverse-start radius -> {rev_r['r']:.2f} at {total} steps", flush=True)
            dial_hist.clear()
        if stage < args.max_stage and len(hist[stage]) >= 200 and sr.get(stage, 0) >= PROMOTE[stage]:
            stage += 1
            print(f"== promoted to stage {stage} at {total} steps")
        # logging
        rec = {"it": it, "steps": total, "stage": stage, "reverse_r": rev_r["r"], "vp_scale": vp["s"], "fade": fade["l"],
               "success_blanked": float(np.mean(blank_hist)) if len(blank_hist) >= 20 else None, "placed_rate": pr, "bc_coef": ppo.bc_coef, "beta": args.beta0 * max(0.0, 1.0 - total / args.beta_steps) if teacher is not None else 0.0, "teacher_drv_aligned": float(np.mean(tdrv_hist)) if tdrv_hist else None, "sps": T * N / (time.time() - t0), "roll_s": t_roll,
               "reward_mean": float(st["rew"].mean()), "std": float(model.log_std.detach().exp().mean()), "std_dims": [round(float(v), 3) for v in model.log_std.detach().exp().cpu()], **upd,
               **{f"success_s{s}": v_ for s, v_ in sr.items()}, **{"t_" + k: v_ for k, v_ in tm.items()}}
        tm.clear()
        if ep_hist:
            for key in ("grasps", "placed", "aligned", "drops", "disturbances", "arm_collisions", "max_level", "steps"):
                rec["ep_" + key] = float(np.mean([e[key] for e in ep_hist]))
            for key in ("collapse", "timeout", "unstable"):
                rec["ep_" + key] = float(np.mean([e[key] for e in ep_hist]))
            comps = defaultdict(list)
            for e in ep_hist:
                for k, v_ in e["reward"].items():
                    comps[k].append(v_)
            for k, v_ in comps.items():
                rec["rc_" + k] = float(np.mean(v_))
        log.write(json.dumps(rec) + "\n"); log.flush()
        if writer:
            for k, v_ in rec.items():
                if isinstance(v_, (int, float)):
                    writer.add_scalar(k, v_, total)
        if it % 5 == 1:
            print(f"it {it} steps {total} stage {stage} rev_r {rev_r['r']:.2f} vp {vp['s']:.2f} fade {fade['l']:.2f} blank_succ {rec['success_blanked'] if rec['success_blanked'] is None else round(rec['success_blanked'], 2)} sps {rec['sps']:.0f} r {rec['reward_mean']:.3f} "
                  f"succ {{{', '.join(f'{s}:{v_:.2f}' for s, v_ in sorted(sr.items()))}}} kl {upd['kl']:.3f} std {rec['std']:.2f}", flush=True)
        # keep the best policy seen (current-stage success over the last 200 episodes): PPO can collapse later
        if vp["s"] >= 1.0 and fade["l"] >= 1.0 and len(hist[stage]) >= 200 and sr.get(stage, 0) > best_score:   # full viewpoint range only
            best_score = sr[stage]
            torch.save({"model": model.state_dict(), "stage": stage, "steps": total, "args": vars(args),
                        "obs_space": venv_obs_shapes(obs), "score": best_score}, out / "best.pt")
        if it % args.ckpt_every == 0 or total >= args.steps:
            ck = {"model": model.state_dict(), "stage": stage, "steps": total, "args": vars(args), "vp_scale": vp["s"], "fade": fade["l"],
                  "obs_space": venv_obs_shapes(obs)}
            torch.save(ck, out / f"ckpt_{total:09d}.pt")
            torch.save(ck, out / "latest.pt")
    venv.close()
    print(f"done: {total} steps in {(time.time() - t_start) / 60:.1f} min")


def venv_obs_shapes(obs):
    return {k: v.shape[1:] for k, v in obs.items()}


if __name__ == "__main__":
    main()
