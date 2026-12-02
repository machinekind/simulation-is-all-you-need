"""Localization dataset: grasp-teacher rollouts with per-episode action noise, single view (vp_scale 0).
Saves depth crops (policy preprocessing), proprio, cam, and the label = nearest block rel. to TCP (m)."""
import sys, numpy as np, torch
sys.path.insert(0, "/Users/maciek/Repos/soarm101")
from multiprocessing import Pool

def work(a):
    S, n, seed, vp = a
    from stacking.config import load
    load("randomization_v1")["viewpoint"]["render_px"] = max(S, 128) if S != 96 else 128
    load("camera_nominal")["roi"]["policy_size"] = [S, S]
    import mujoco
    from stacking.env import StackingEnv
    from stacking.ppo import ActorCritic
    torch.set_num_threads(1)
    e = StackingEnv(stage=1, obs_mode="depth", rand="full", viewpoint="wide", n_views=1, seed=seed)
    ts = StackingEnv(stage=1, obs_mode="state", rand="full").observation_space
    t = ActorCritic(ts, 5, "state"); t.load_state_dict(torch.load("/Users/maciek/Repos/soarm101/teachers/grasp_v3.pt", map_location="cpu", weights_only=False)["model"]); t.eval()
    rng = np.random.default_rng(seed)
    D, P, C, Y = [], [], [], []
    ep = 0
    while len(Y) < n:
        o, _ = e.reset(seed=seed * 1000 + ep, options={"vp_scale": vp}); ep += 1
        sd = rng.uniform(0.1, 0.6)
        for v in e.views:                       # no frame latency / stale frames: image matches the label
            v["lat"], v["p_skip"] = 0, 0.0
        for _ in range(60):
            # decorrelate block from arm: the teacher drove the arm toward the block, so move the free block by a
            # random offset (+-6 cm, random yaw) before rendering this sample, then restore it
            i = e.free_idx[0]
            bid = e.ids.blocks[i]
            p0, y0, _ = e._block_state(i)
            qsave = e.data.qpos.copy(); vsave = e.data.qvel.copy()
            for _try in range(50):
                p = p0[:2] + rng.uniform(-0.06, 0.06, 2)
                if np.linalg.norm(p - np.asarray(e.stack_c)) > 0.07:
                    break
            e._place_block(i, [p[0], p[1], p0[2]], rng.uniform(-np.pi, np.pi))
            mujoco.mj_forward(e.model, e.data)
            s_ = e._obs()
            D.append(s_["depth"].astype(np.float16)); P.append(s_["proprio"]); C.append(s_["cam"]); Y.append(s_["priv"][:3] / 10)
            e.data.qpos[:] = qsave; e.data.qvel[:] = vsave; mujoco.mj_forward(e.model, e.data)
            with torch.no_grad():
                mu = t.dist({"proprio": torch.as_tensor(o["proprio"])[None], "goal": torch.as_tensor(o["goal_true"])[None],
                             "priv": torch.as_tensor(o["priv"])[None]}).mean[0].numpy()
            o, r, term, trunc, _ = e.step(np.clip(mu + rng.normal(0, sd, 5), -1, 1))
            if term or trunc or len(Y) >= n:
                break
    return np.stack(D), np.stack(P), np.stack(C), np.stack(Y)

if __name__ == "__main__":
    S, n_train, n_test, vp, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
    W = 8
    jobs = [(S, n_train // W, 100 + k, vp) for k in range(W)] + [(S, n_test // W, 900 + k, vp) for k in range(W)]
    with Pool(W) as p:
        res = p.map(work, jobs)
    for name, part in (("train", res[:W]), ("test", res[W:])):
        np.savez(f"{out}_{name}.npz", depth=np.concatenate([r[0] for r in part]), proprio=np.concatenate([r[1] for r in part]),
                 cam=np.concatenate([r[2] for r in part]), y=np.concatenate([r[3] for r in part]))
    print("saved", out)
