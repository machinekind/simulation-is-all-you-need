#!/usr/bin/env python3
"""H100 Hopper-Optimized Depth-Only Closed-Loop Grasp + Gentle-Lift Trainer (DAgger -> Asymmetric PPO).

Trains `DepthGraspPolicy` using PURE 3-channel Orbbec metric depth [depth/0.45, relief_5cm, valid_mask] + 24-D proprio
(ZERO RGB, ZERO Kinect, ZERO extrinsics!) across randomized procedural shapes, Christmas ornaments, brittle
weld-joined pierniki, randomized storage boxes, and zip-tie mount randomization (+-12 mm, +-5 deg, +-3 deg FOV).

Usage (1x H100 GPU):
  python scripts/train_depth_grasp.py --backend warp --envs 512 --eval-envs 64 \
      --dagger-iters 45 --ppo-iters 220 --run-dir runs/depth_grasp_v2

Usage (local CPU smoke test):
  python scripts/train_depth_grasp.py --backend cpu --envs 2 --eval-envs 2 \
      --dagger-iters 1 --ppo-iters 1 --rollout-steps 8 --mb-envs 2 --no-compile
"""
from __future__ import annotations

import argparse
from collections import deque
import contextlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from picking.rl.depth_policy import (
    DEPTH_ACT_DIM,
    DEPTH_IN_CH,
    DEPTH_PRIV_DIM,
    DEPTH_PROPRIO_DIM,
    DepthAsymmetricCritic,
    DepthGraspPolicy,
)
from picking.rl.grasp_env import (
    GRASP_MAX_STEPS,
    IMG_SIZE,
    CpuGraspLiftEnv,
    WarpGraspLiftEnv,
)
from picking.rl.grasp_env_v3 import (
    GRASP_V3_MAX_STEPS,
    CpuGraspLiftEnvV3,
    SubprocCpuGraspEnvV3,
    WarpGraspLiftEnvV3,
)


def parse_args():
    p = argparse.ArgumentParser(description="H100 Depth-Only Grasp+Lift RL Trainer")
    p.add_argument("--env", choices=("v2", "v3"), default="v2",
                   help="v2=ornaments/pierniki (3 slots), v3=GSO+procedural 4-10 item clutter & rim/handle grasps")
    p.add_argument("--backend", choices=("warp", "cpu"), default="warp")
    p.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    p.add_argument("--envs", type=int, default=512)
    p.add_argument("--eval-envs", type=int, default=64)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--rollout-steps", type=int, default=32)
    p.add_argument("--mb-envs", type=int, default=64)
    p.add_argument("--dagger-iters", type=int, default=60)
    p.add_argument("--ppo-iters", type=int, default=220)
    p.add_argument("--critic-warmup", type=int, default=6)
    p.add_argument("--dagger-epochs", type=int, default=4)
    p.add_argument("--ppo-epochs", type=int, default=3)
    p.add_argument("--lr-dagger", type=float, default=6e-4)
    p.add_argument("--lr-actor", type=float, default=1.2e-4)
    p.add_argument("--lr-critic", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.985)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-eps", type=float, default=0.20)
    p.add_argument("--target-kl", type=float, default=0.030)
    p.add_argument("--ent-coef", type=float, default=0.004)
    p.add_argument("--aux-dagger", type=float, default=0.80)
    p.add_argument("--aux-ppo", type=float, default=0.10)
    p.add_argument("--beta-min", type=float, default=0.15,
                   help="Minimum teacher mixing beta in DAgger (use >=0.45 in multi-object clutter)")
    p.add_argument("--eval-every-dagger", type=int, default=9)
    p.add_argument("--eval-every-ppo", type=int, default=15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-dir", type=str, default="runs/depth_grasp_v2")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--init-from", type=str, default="",
                   help="Warm-start policy weights only from an earlier checkpoint (starts fresh at DAgger iter 0)")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    return p.parse_args()


def _clean_state_dict(sd: dict) -> dict:
    return {k.replace("._orig_mod.", ".").replace("_orig_mod.", ""): v for k, v in sd.items()}


def save_ckpt(path: Path, policy: DepthGraspPolicy, critic: DepthAsymmetricCritic,
              opt_a, opt_c, stage: str, step_idx: int, total_env_steps: int, best_score: float, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save({
        "policy": _clean_state_dict(policy.state_dict()),
        "critic": _clean_state_dict(critic.state_dict()),
        "opt_a": opt_a.state_dict(),
        "opt_c": opt_c.state_dict(),
        "stage": stage,
        "step_idx": step_idx,
        "total_env_steps": total_env_steps,
        "best_score": best_score,
        "args": vars(args),
    }, tmp)
    tmp.replace(path)


def _amp_ctx(use_bf16: bool):
    if use_bf16:
        return torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=True)
    return contextlib.nullcontext()


@torch.no_grad()
def evaluate_heldout(eval_env, policy: DepthGraspPolicy, device: torch.device,
                     use_bf16: bool, n_episodes: int = 64) -> dict:
    """Unbiased per-world deterministic evaluation on unseen held-out scenes + zip-tie noise."""
    policy.eval()
    done_eps: list[dict] = []
    max_steps = max(GRASP_MAX_STEPS, GRASP_V3_MAX_STEPS) + 4
    while len(done_eps) < n_episodes:
        obs = eval_env.reset_all()
        h = policy.init_hidden(eval_env.n, device)
        first_ep: dict[int, dict] = {}
        for _ in range(max_steps):
            depth = obs["depth"].to(device, non_blocking=True)
            proprio = obs["proprio"].to(device, non_blocking=True)
            with _amp_ctx(use_bf16):
                act, _, _, _, h = policy.step(depth, proprio, h, deterministic=True)
            obs, _, done, fin = eval_env.step(act)
            if done.any():
                h = h * (~done.to(device)).float().view(1, -1, 1)
            for e in fin:
                w = int(e["world"])
                if w not in first_ep:
                    first_ep[w] = e
            if len(first_ep) >= eval_env.n:
                break
        done_eps.extend(first_ep.values())
    policy.train()

    eps = done_eps[:n_episodes]
    if not eps:
        return {"n": 0, "intact_lift": 0.0, "fragile_lift": 0.0, "fragile_break": 0.0, "avg_return": 0.0, "avg_steps": 0.0}
    n = len(eps)
    succ = sum(e["success"] for e in eps) / n
    frag = [e for e in eps if e["fragile"]]
    frag_lift = (sum(e["success"] for e in frag) / len(frag)) if frag else 0.0
    frag_brk = (sum(e["broken"] for e in frag) / len(frag)) if frag else 0.0
    avg_ret = sum(e["return"] for e in eps) / n
    avg_st = sum(e["steps"] for e in eps) / n
    return {
        "n": n,
        "intact_lift": float(succ),
        "fragile_lift": float(frag_lift),
        "fragile_break": float(frag_brk),
        "n_fragile": len(frag),
        "avg_return": float(avg_ret),
        "avg_steps": float(avg_st),
    }


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if torch.cuda.is_available() and args.backend == "warp":
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "metrics.jsonl"

    print(f"[setup] env={args.env} backend={args.backend} envs={args.envs} eval_envs={args.eval_envs} "
          f"T={args.rollout_steps} mb_envs={args.mb_envs} run_dir={run_dir}", flush=True)

    if args.env == "v3":
        if args.backend == "warp":
            env = WarpGraspLiftEnvV3(nworld=args.envs, seed=args.seed, mode="train",
                                     ziptie_noise=True, workers=args.workers)
            eval_env = WarpGraspLiftEnvV3(nworld=args.eval_envs, seed=args.seed + 77777, mode="eval",
                                          ziptie_noise=True, workers=max(4, args.workers // 2))
        elif args.workers > 1 and args.envs >= 2:
            env = SubprocCpuGraspEnvV3(nworld=args.envs, workers=args.workers, seed=args.seed, mode="train",
                                       ziptie_noise=True, render_depth=True, device=args.device)
            eval_env = SubprocCpuGraspEnvV3(nworld=args.eval_envs, workers=min(args.workers, max(2, args.eval_envs)),
                                            seed=args.seed + 77777, mode="eval",
                                            ziptie_noise=True, render_depth=True, device=args.device)
        else:
            env = CpuGraspLiftEnvV3(nworld=args.envs, seed=args.seed, mode="train",
                                    ziptie_noise=True, render_depth=True)
            eval_env = CpuGraspLiftEnvV3(nworld=args.eval_envs, seed=args.seed + 77777, mode="eval",
                                         ziptie_noise=True, render_depth=True)
    else:
        if args.backend == "warp":
            env = WarpGraspLiftEnv(nworld=args.envs, seed=args.seed, mode="train",
                                   ziptie_noise=True, workers=args.workers)
            eval_env = WarpGraspLiftEnv(nworld=args.eval_envs, seed=args.seed + 77777, mode="eval_festive",
                                        ziptie_noise=True, workers=max(4, args.workers // 2))
        else:
            env = CpuGraspLiftEnv(nworld=args.envs, seed=args.seed, mode="train", ziptie_noise=True, render_depth=True)
            eval_env = CpuGraspLiftEnv(nworld=args.eval_envs, seed=args.seed + 77777, mode="eval_festive",
                                       ziptie_noise=True, render_depth=True)

    if args.device == "auto":
        device = env.tdev
    else:
        device = torch.device(args.device)
    use_bf16 = (device.type == "cuda") and (not args.no_bf16)
    N = env.n
    T = args.rollout_steps
    mb_envs = min(args.mb_envs, N)

    policy = DepthGraspPolicy().to(device)
    critic = DepthAsymmetricCritic().to(device)
    n_params = sum(p.numel() for p in policy.parameters())
    print(f"[model] DepthGraspPolicy params={n_params/1e6:.2f}M | device={device} | bf16={use_bf16}", flush=True)

    fused_kw = {"fused": True} if device.type == "cuda" else {}
    opt_a = torch.optim.AdamW(policy.parameters(), lr=args.lr_dagger, weight_decay=1e-4, **fused_kw)
    opt_c = torch.optim.Adam(critic.parameters(), lr=args.lr_critic, **fused_kw)

    start_stage = "dagger"
    start_iter = 0
    total_env_steps = 0
    best_score = -1e9

    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        policy.load_state_dict(_clean_state_dict(ck["policy"]))
        critic.load_state_dict(_clean_state_dict(ck["critic"]))
        opt_a.load_state_dict(ck["opt_a"])
        opt_c.load_state_dict(ck["opt_c"])
        start_stage = ck.get("stage", "dagger")
        start_iter = int(ck.get("step_idx", 0))
        total_env_steps = int(ck.get("total_env_steps", 0))
        best_score = float(ck.get("best_score", -1e9))
        print(f"[resume] loaded {args.resume} at stage={start_stage} iter={start_iter} "
              f"steps={total_env_steps} best_score={best_score:.3f}", flush=True)
    elif args.init_from and Path(args.init_from).exists():
        ck = torch.load(args.init_from, map_location=device, weights_only=False)
        policy.load_state_dict(_clean_state_dict(ck["policy"]))
        print(f"[init-from] warm-started policy weights from {args.init_from} (fresh DAgger -> PPO)", flush=True)

    if device.type == "cuda" and (not args.no_compile):
        try:
            policy.vis_enc = torch.compile(policy.vis_enc)
            print("[opt] torch.compile(policy.vis_enc) enabled", flush=True)
        except Exception as e:
            print(f"[opt] torch.compile skipped: {e}", flush=True)

    # Pre-allocated fp32 rollout buffers on device (zero per-iter reallocations!)
    buf_depth = torch.empty((N, T, DEPTH_IN_CH, IMG_SIZE, IMG_SIZE), dtype=torch.float32, device=device)
    buf_prop = torch.empty((N, T, DEPTH_PROPRIO_DIM), dtype=torch.float32, device=device)
    buf_priv = torch.empty((N, T, DEPTH_PRIV_DIM), dtype=torch.float32, device=device)
    buf_act = torch.empty((N, T, DEPTH_ACT_DIM), dtype=torch.float32, device=device)
    buf_logp = torch.empty((N, T), dtype=torch.float32, device=device)
    buf_rew = torch.empty((N, T), dtype=torch.float32, device=device)
    buf_done = torch.empty((N, T), dtype=torch.bool, device=device)
    buf_val = torch.empty((N, T), dtype=torch.float32, device=device)
    buf_tact = torch.empty((N, T, DEPTH_ACT_DIM), dtype=torch.float32, device=device)
    buf_aux = torch.empty((N, T, 6), dtype=torch.float32, device=device)

    # Per-action weights for DAgger (emphasize XY alignment, yaw alignment, grip & gentle torque!)
    act_w = torch.tensor([2.0, 2.0, 1.2, 2.0, 1.5, 1.5], dtype=torch.float32, device=device)

    obs = env.reset_all()
    h = policy.init_hidden(N, device)
    recent_eps: deque[dict] = deque(maxlen=400)
    t_start = time.time()

    def collect_rollout(beta: float = 0.0, need_teacher: bool = False):
        nonlocal obs, h, total_env_steps
        h0 = h.clone()
        policy.eval()
        for t in range(T):
            depth = obs["depth"].to(device, non_blocking=True)
            prop = obs["proprio"].to(device, non_blocking=True)
            priv = obs["priv"].to(device, non_blocking=True)

            buf_depth[:, t] = depth
            buf_prop[:, t] = prop
            buf_priv[:, t] = priv

            with torch.no_grad(), _amp_ctx(use_bf16):
                act_s, logp_s, _, h_last, h_next = policy.step(depth, prop, h, deterministic=False)
                val_s = critic(priv, prop, h_last).float()

            buf_val[:, t] = val_s

            if need_teacher:
                t_act, aux_t = env.teacher_actions_and_aux()
                t_act = t_act.to(device, non_blocking=True)
                aux_t = aux_t.to(device, non_blocking=True)
                buf_tact[:, t] = t_act
                buf_aux[:, t] = aux_t
                if beta > 0.0:
                    use_t = (torch.rand(N, device=device) < beta).unsqueeze(-1)
                    act_exec = torch.where(use_t, t_act, act_s)
                else:
                    act_exec = act_s
            else:
                _, aux_t = env.teacher_actions_and_aux()
                buf_aux[:, t] = aux_t.to(device, non_blocking=True)
                act_exec = act_s

            buf_act[:, t] = act_exec
            buf_logp[:, t] = logp_s

            obs, rew, done, fin = env.step(act_exec)
            buf_rew[:, t] = rew.to(device, non_blocking=True)
            buf_done[:, t] = done.to(device, non_blocking=True)

            h = h_next * (~buf_done[:, t]).float().view(1, N, 1)
            total_env_steps += N
            if fin:
                recent_eps.extend(fin)

        # Bootstrap value at T
        with torch.no_grad(), _amp_ctx(use_bf16):
            _, _, _, h_boot, _ = policy.step(
                obs["depth"].to(device, non_blocking=True),
                obs["proprio"].to(device, non_blocking=True),
                h, deterministic=True,
            )
            v_next = critic(
                obs["priv"].to(device, non_blocking=True),
                obs["proprio"].to(device, non_blocking=True),
                h_boot,
            ).float()

        # GAE (strictly fp32!)
        adv = torch.zeros((N, T), dtype=torch.float32, device=device)
        last_gae = torch.zeros(N, dtype=torch.float32, device=device)
        for t in reversed(range(T)):
            nt = (~buf_done[:, t]).float()
            nv = v_next if t == T - 1 else buf_val[:, t + 1]
            delta = buf_rew[:, t] + args.gamma * nv * nt - buf_val[:, t]
            last_gae = delta + args.gamma * args.gae_lambda * nt * last_gae
            adv[:, t] = last_gae
        ret = adv + buf_val
        policy.train()
        return h0, adv, ret

    def train_stats() -> dict:
        if not recent_eps:
            return {"tr_lift": 0.0, "tr_fbrk": 0.0, "tr_ret": 0.0}
        eps = list(recent_eps)
        tr_lift = sum(e["success"] for e in eps) / len(eps)
        frag = [e for e in eps if e["fragile"]]
        tr_fbrk = (sum(e["broken"] for e in frag) / len(frag)) if frag else 0.0
        tr_ret = sum(e["return"] for e in eps) / len(eps)
        return {"tr_lift": tr_lift, "tr_fbrk": tr_fbrk, "tr_ret": tr_ret}

    def maybe_log_eval(stage: str, it: int, extra: dict):
        nonlocal best_score
        ev = evaluate_heldout(eval_env, policy, device, use_bf16, n_episodes=max(args.eval_envs, 4))
        score = ev["intact_lift"] - 0.5 * ev["fragile_break"] + 1e-4 * ev["avg_return"]
        is_best = score > best_score
        if is_best:
            best_score = score
            save_ckpt(run_dir / "best.pt", policy, critic, opt_a, opt_c, stage, it, total_env_steps, best_score, args)
        save_ckpt(run_dir / "latest.pt", policy, critic, opt_a, opt_c, stage, it, total_env_steps, best_score, args)
        print(f"  >> HELD-OUT [{stage} {it}] intact_lift={100*ev['intact_lift']:.1f}% | "
              f"fragile_lift={100*ev['fragile_lift']:.1f}% | fragile_break={100*ev['fragile_break']:.1f}% "
              f"({ev.get('n_fragile', 0)} cookies) | ret={ev['avg_return']:+.2f} | steps={ev['avg_steps']:.1f}"
              + (" *BEST*" if is_best else ""), flush=True)
        rec = {"stage": stage, "iter": it, "total_steps": total_env_steps, "elapsed_s": round(time.time() - t_start, 1),
               **extra, **{f"eval_{k}": v for k, v in ev.items()}}
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    # =========================================================================
    # STAGE 1: STATELESS REACTIVE DAGGER (Depth-Only BC + Aux Pose/Width + Warm Critic)
    # =========================================================================
    if start_stage == "dagger" and args.dagger_iters > 0:
        for pg in opt_a.param_groups:
            pg["lr"] = args.lr_dagger
        for it in range(start_iter, args.dagger_iters):
            t0 = time.time()
            # 10-iter pure teacher warmup so DepthOnlyEncoder locks onto object/jaws cleanly, then smooth DAgger!
            warmup = min(10, args.dagger_iters // 5)
            if it < warmup:
                beta = 1.0
            else:
                frac = (it - warmup) / max(1, args.dagger_iters - warmup - 1)
                beta = max(args.beta_min, 1.0 - (1.0 - args.beta_min) * min(1.0, frac / 0.88))
            lr_d = args.lr_dagger * (0.35 + 0.65 * 0.5 * (1.0 + math.cos(math.pi * it / max(1, args.dagger_iters - 1))))
            for pg in opt_a.param_groups:
                pg["lr"] = lr_d
            h0, _, ret = collect_rollout(beta=beta, need_teacher=True)

            bc_acc = aux_acc = v_acc = 0.0
            n_upd = 0
            for _ in range(args.dagger_epochs):
                perm = torch.randperm(N, device=device)
                for s in range(0, N, mb_envs):
                    idx = perm[s:s + mb_envs]
                    with _amp_ctx(use_bf16):
                        mu, h_seq, aux_p = policy.forward_seq(
                            buf_depth[idx], buf_prop[idx], buf_done[idx], h0[:, idx],
                        )
                        bc_per_dim = F.smooth_l1_loss(mu.float(), buf_tact[idx], beta=0.15, reduction="none")
                        loss_bc = (bc_per_dim * act_w).mean()
                        loss_aux = F.smooth_l1_loss(aux_p.float(), buf_aux[idx], beta=0.5)
                        loss_a = loss_bc + args.aux_dagger * loss_aux

                    opt_a.zero_grad(set_to_none=True)
                    loss_a.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                    opt_a.step()

                    # Pre-train critic in second half of DAgger so Stage 2 starts warm!
                    if it >= args.dagger_iters // 3:
                        with _amp_ctx(use_bf16):
                            v_p = critic(buf_priv[idx], buf_prop[idx], h_seq.detach())
                            loss_v = F.mse_loss(v_p.float(), ret[idx])
                        opt_c.zero_grad(set_to_none=True)
                        loss_v.backward()
                        nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                        opt_c.step()
                        v_acc += float(loss_v.item())

                    bc_acc += float(loss_bc.item())
                    aux_acc += float(loss_aux.item())
                    n_upd += 1

            dt = time.time() - t0
            sps = (N * T) / max(dt, 1e-6)
            ts = train_stats()
            print(f"[DAgger {it+1:3d}/{args.dagger_iters}] beta={beta:.2f} | bc={bc_acc/n_upd:.4f} "
                  f"aux={aux_acc/n_upd:.4f} v={v_acc/max(1,n_upd):.3f} | "
                  f"tr_lift={100*ts['tr_lift']:.1f}% tr_fbrk={100*ts['tr_fbrk']:.1f}% | "
                  f"{sps:.0f} sps | steps={total_env_steps/1e6:.2f}M", flush=True)

            if (it + 1) % args.eval_every_dagger == 0 or (it + 1) == args.dagger_iters:
                maybe_log_eval("dagger", it + 1, {"beta": beta, "bc": bc_acc / n_upd, "sps": sps, **ts})

        # Reload best DAgger checkpoint weights before handing off to Stage 2 PPO!
        best_p = run_dir / "best.pt"
        if best_p.exists():
            ck_b = torch.load(best_p, map_location=device, weights_only=False)
            policy.load_state_dict(_clean_state_dict(ck_b["policy"]))
            print(f"[handoff] reloaded peak DAgger policy from {best_p} (best_score={best_score:.3f}) for Stage 2 PPO", flush=True)
        start_stage = "ppo"
        start_iter = 0
    elif start_stage == "dagger" and args.dagger_iters == 0:
        start_stage = "ppo"
        start_iter = 0

    # =========================================================================
    # STAGE 2: PURE ASYMMETRIC-CRITIC PPO (Physical Intact Lift & Fragile Safety!)
    # =========================================================================
    if start_stage == "ppo" and args.ppo_iters > 0:
        if start_iter == 0 and best_score < -1e8:
            maybe_log_eval("ppo", 0, {"kl": 0.0, "v": 0.0, "sps": 0.0})
        # Reset log_std to healthy exploration right at start of PPO (if starting fresh)
        if start_iter == 0:
            with torch.no_grad():
                policy.log_std.copy_(torch.tensor([-2.1, -2.1, -2.1, -2.0, -1.35, -1.35], device=device))

        for it in range(start_iter, args.ppo_iters):
            t0 = time.time()
            prog = it / max(1, args.ppo_iters - 1)
            lr_a = args.lr_actor * (1.0 - 0.75 * prog)
            lr_c = args.lr_critic * (1.0 - 0.65 * prog)
            for pg in opt_a.param_groups:
                pg["lr"] = lr_a
            for pg in opt_c.param_groups:
                pg["lr"] = lr_c

            h0, adv, ret = collect_rollout(beta=0.0, need_teacher=False)
            adv_norm = (adv - adv.mean()) / (adv.std() + 1e-6)
            critic_only = it < args.critic_warmup

            pg_acc = v_acc = ent_acc = kl_acc = aux_acc = 0.0
            n_upd = 0
            kl_stop = False
            for _ in range(args.ppo_epochs):
                if kl_stop:
                    break
                perm = torch.randperm(N, device=device)
                for s in range(0, N, mb_envs):
                    idx = perm[s:s + mb_envs]
                    with _amp_ctx(use_bf16):
                        mu, h_seq, aux_p = policy.forward_seq(
                            buf_depth[idx], buf_prop[idx], buf_done[idx], h0[:, idx],
                        )
                        v_p = critic(buf_priv[idx], buf_prop[idx], h_seq.detach())

                    # Strict fp32 PPO ratio & KL math
                    mu32 = mu.float()
                    std32 = policy.log_std.exp().clamp(0.03, 0.55).float().view(1, 1, -1)
                    dist = torch.distributions.Normal(mu32, std32)
                    new_logp = dist.log_prob(buf_act[idx]).sum(dim=-1)
                    ent = dist.entropy().sum(dim=-1).mean()
                    log_ratio = (new_logp - buf_logp[idx]).clamp(-10.0, 10.0)
                    ratio = log_ratio.exp()
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()

                    if (not critic_only) and float(approx_kl.item()) > 1.5 * args.target_kl:
                        kl_stop = True
                        break

                    loss_v = F.mse_loss(v_p.float(), ret[idx])
                    opt_c.zero_grad(set_to_none=True)
                    loss_v.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    opt_c.step()

                    if not critic_only:
                        a_mb = adv_norm[idx]
                        surr1 = ratio * a_mb
                        surr2 = ratio.clamp(1.0 - args.clip_eps, 1.0 + args.clip_eps) * a_mb
                        loss_pg = -torch.minimum(surr1, surr2).mean()
                        loss_aux = F.smooth_l1_loss(aux_p.float(), buf_aux[idx], beta=0.5)
                        loss_a = loss_pg - args.ent_coef * ent + args.aux_ppo * loss_aux

                        opt_a.zero_grad(set_to_none=True)
                        loss_a.backward()
                        nn.utils.clip_grad_norm_(policy.parameters(), 0.7)
                        opt_a.step()
                        pg_acc += float(loss_pg.item())
                        aux_acc += float(loss_aux.item())

                    v_acc += float(loss_v.item())
                    ent_acc += float(ent.item())
                    kl_acc += float(approx_kl.item())
                    n_upd += 1

            dt = time.time() - t0
            sps = (N * T) / max(dt, 1e-6)
            ts = train_stats()
            tag = "V-WARM" if critic_only else "PPO   "
            print(f"[{tag} {it+1:3d}/{args.ppo_iters}] pg={pg_acc/max(1,n_upd):+.4f} v={v_acc/max(1,n_upd):.3f} "
                  f"kl={kl_acc/max(1,n_upd):.4f} ent={ent_acc/max(1,n_upd):.2f} | "
                  f"tr_lift={100*ts['tr_lift']:.1f}% tr_fbrk={100*ts['tr_fbrk']:.1f}% ret={ts['tr_ret']:+.2f} | "
                  f"{sps:.0f} sps | steps={total_env_steps/1e6:.2f}M", flush=True)

            if (it + 1) % args.eval_every_ppo == 0 or (it + 1) == args.ppo_iters:
                maybe_log_eval("ppo", it + 1, {"kl": kl_acc / max(1, n_upd), "v": v_acc / max(1, n_upd), "sps": sps, **ts})

    env.close()
    eval_env.close()
    print(f"[done] total_steps={total_env_steps/1e6:.2f}M best_score={best_score:.3f} elapsed={(time.time()-t_start)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
