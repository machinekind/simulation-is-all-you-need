"""Minimal subprocess vector env with same-step autoreset.

step() returns the reset observation for finished envs and puts the final observation in
info["final_obs"] so PPO can bootstrap truncated (time-limit) episodes correctly.
Workers use the 'spawn' context (macOS); each builds its own MuJoCo model and GL context.
"""
from __future__ import annotations

import multiprocessing as mp
import traceback

import numpy as np


def _worker(remote, kwargs, seed):
    from .env import StackingEnv
    try:
        env = StackingEnv(seed=seed, **kwargs)
        rng = np.random.default_rng(seed)
        while True:
            cmd, data = remote.recv()
            if cmd == "reset":
                obs, _ = env.reset(seed=int(rng.integers(2**31)), options=data)
                remote.send(obs)
            elif cmd == "step":
                action, opts = data
                if opts and "done_gate" in opts:      # build stop rule (temporal.StopRule): per-step gate
                    env.done_gate = opts["done_gate"]
                obs, r, term, trunc, info = env.step(action)
                out = {"terminated": term, "truncated": trunc}
                if term or trunc:
                    st = info["episode_stats"]
                    out["episode"] = {"stage": env.stage, "success": st.success, "grasps": st.grasps,
                                      "placed": st.placed_stable, "aligned": st.placed_aligned, "drops": st.drops, "hangs": getattr(st, "hangs", 0),
                                      "collapse": st.collapse, "disturbances": st.disturbances, "arm_collisions": st.arm_collisions,
                                      "max_level": st.max_level, "steps": st.steps, "timeout": st.timeout,
                                      "unstable": st.sim_unstable, "reward": dict(st.reward),
                                      "place_err_xy": list(st.place_err_xy), "place_err_yaw": list(st.place_err_yaw),
                                      "n_total": env.n_total, "floor": int(getattr(env, "n_target", env.n_total) == 1), "tower_touch": getattr(st, "tower_touch", 0), "other_moved": getattr(st, "other_moved", 0), "n_pre": getattr(env, "n_pre", 0), "build": env.build_summary() if env.stage == 6 else None}
                    out["final_obs"] = obs
                    obs, _ = env.reset(seed=int(rng.integers(2**31)), options=opts)
                remote.send((obs, r, out))
            elif cmd == "close":
                remote.close()
                return
    except Exception:
        remote.send(("__error__", traceback.format_exc()))
        raise


class SubprocVecEnv:
    def __init__(self, n: int, env_kwargs: dict, seed: int = 0):
        ctx = mp.get_context("spawn")
        self.n = n
        self.remotes, self.procs = [], []
        for i in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, env_kwargs, seed * 1000 + i), daemon=True)
            p.start()
            b.close()
            self.remotes.append(a)
            self.procs.append(p)

    def _recv(self, r):
        out = r.recv()
        if isinstance(out, tuple) and len(out) == 2 and isinstance(out[0], str) and out[0] == "__error__":
            raise RuntimeError(out[1])
        return out

    def reset(self, options: list[dict] | None = None):
        for i, r in enumerate(self.remotes):
            r.send(("reset", (options or [{}] * self.n)[i]))
        return _stack([self._recv(r) for r in self.remotes])

    def step(self, actions: np.ndarray, options: list[dict] | None = None):
        for i, r in enumerate(self.remotes):
            r.send(("step", (actions[i], (options or [{}] * self.n)[i])))
        res = [self._recv(r) for r in self.remotes]
        obs = _stack([x[0] for x in res])
        rew = np.array([x[1] for x in res], np.float32)
        infos = [x[2] for x in res]
        return obs, rew, infos

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)


def _stack(obs_list):
    return {k: np.stack([o[k] for o in obs_list]) for k in obs_list[0]}
