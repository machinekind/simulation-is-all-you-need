"""Subprocess vector env with shared-memory observations and asynchronous, per-group stepping.

* Shared memory: every observation array (RGB renders, depth, proprio, ...) lives in one shared block per key,
  shape (n_envs, *shape). Workers write their slot in place; the pipe carries only rewards / flags / episode stats
  (and the final observation of a finished episode, once per episode). No pickling of megabytes of images per step.
* Async groups: step_async(group, actions) returns immediately; step_wait(group) collects. The trainer simulates one
  half of the envs while the GPU runs Depth Anything + the policy on the other half (scripts/train.py --groups 2).
Same-step autoreset semantics as stacking/vecenv.SubprocVecEnv: a finished env returns its reset observation and
puts the final observation in info["final_obs"].
"""
from __future__ import annotations

import multiprocessing as mp
import traceback
from multiprocessing import shared_memory

import numpy as np


def _episode(env, st):
    return {"stage": env.stage, "success": st.success, "grasps": st.grasps, "placed": st.placed_stable,
            "aligned": st.placed_aligned, "drops": st.drops, "hangs": getattr(st, "hangs", 0), "collapse": st.collapse, "disturbances": st.disturbances,
            "arm_collisions": st.arm_collisions, "max_level": st.max_level, "steps": st.steps, "timeout": st.timeout,
            "unstable": st.sim_unstable, "reward": dict(st.reward), "place_err_xy": list(st.place_err_xy),
            "place_err_yaw": list(st.place_err_yaw), "n_total": env.n_total, "build": env.build_summary() if env.stage == 6 else None}


def _worker(remote, kwargs, seed, idx, layout):
    from .env import StackingEnv
    shms = {k: shared_memory.SharedMemory(name=name) for k, (name, shape, dtype) in layout.items()}
    views = {k: np.ndarray((shape[0],) + tuple(shape[1:]), dtype=np.dtype(dtype), buffer=shms[k].buf)
             for k, (name, shape, dtype) in layout.items()}

    def write(obs):
        for k, v in views.items():
            v[idx] = obs[k]
    try:
        env = StackingEnv(seed=seed, **kwargs)
        rng = np.random.default_rng(seed)
        while True:
            cmd, data = remote.recv()
            if cmd == "reset":
                obs, _ = env.reset(seed=int(rng.integers(2**31)), options=data)
                write(obs)
                remote.send(True)
            elif cmd == "step":
                action, opts = data
                if opts and "done_gate" in opts:      # build stop rule (temporal.StopRule): per-step gate
                    env.done_gate = opts["done_gate"]
                obs, r, term, trunc, info = env.step(action)
                out = {"terminated": term, "truncated": trunc}
                if term or trunc:
                    out["episode"] = _episode(env, info["episode_stats"])
                    out["final_obs"] = obs                       # once per episode: fine through the pipe
                    obs, _ = env.reset(seed=int(rng.integers(2**31)), options=opts)
                write(obs)
                remote.send((float(r), out))
            elif cmd == "close":
                remote.close()
                return
    except Exception:
        remote.send(("__error__", traceback.format_exc()))
        raise
    finally:
        for s in shms.values():
            s.close()


class SharedVecEnv:
    def __init__(self, n: int, env_kwargs: dict, obs_space, seed: int = 0, groups: int = 1):
        ctx = mp.get_context("spawn")
        self.n = n
        self.shms, self.layout, self.views = {}, {}, {}
        for k, sp in obs_space.spaces.items():
            shape = (n,) + tuple(sp.shape)
            dt = np.dtype(sp.dtype)
            shm = shared_memory.SharedMemory(create=True, size=max(1, int(np.prod(shape)) * dt.itemsize))
            self.shms[k] = shm
            self.layout[k] = (shm.name, shape, dt.str)
            self.views[k] = np.ndarray(shape, dtype=dt, buffer=shm.buf)
        self.remotes, self.procs = [], []
        for i in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, env_kwargs, seed * 1000 + i, i, self.layout), daemon=True)
            p.start()
            b.close()
            self.remotes.append(a)
            self.procs.append(p)
        bounds = np.linspace(0, n, groups + 1).astype(int)
        self.groups = [np.arange(bounds[g], bounds[g + 1]) for g in range(groups)]
        self.pending = [False] * groups

    def _recv(self, r):
        out = r.recv()
        if isinstance(out, tuple) and len(out) == 2 and isinstance(out[0], str) and out[0] == "__error__":
            raise RuntimeError(out[1])
        return out

    def _obs(self, idx):
        return {k: v[idx].copy() for k, v in self.views.items()}

    def reset(self, options: list[dict] | None = None):
        opts = options or [{}] * self.n
        for i, r in enumerate(self.remotes):
            r.send(("reset", opts[i]))
        for r in self.remotes:
            self._recv(r)
        return self._obs(np.arange(self.n))

    def step_async(self, g: int, actions: np.ndarray, options: list[dict] | None = None):
        """actions / options for the envs of group g only (in group order)."""
        idx = self.groups[g]
        for j, i in enumerate(idx):
            self.remotes[i].send(("step", (actions[j], (options or [{}] * len(idx))[j])))
        self.pending[g] = True

    def step_wait(self, g: int):
        idx = self.groups[g]
        res = [self._recv(self.remotes[i]) for i in idx]
        self.pending[g] = False
        return self._obs(idx), np.array([x[0] for x in res], np.float32), [x[1] for x in res]

    def step(self, actions: np.ndarray, options: list[dict] | None = None):
        """Synchronous step of all envs (compatibility with SubprocVecEnv)."""
        for g, idx in enumerate(self.groups):
            self.step_async(g, actions[idx], None if options is None else [options[i] for i in idx])
        outs = [self.step_wait(g) for g in range(len(self.groups))]
        obs = {k: np.concatenate([o[0][k] for o in outs]) for k in outs[0][0]}
        return obs, np.concatenate([o[1] for o in outs]), sum((o[2] for o in outs), [])

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)
        for s in self.shms.values():
            try:
                s.close(); s.unlink()
            except Exception:
                pass
