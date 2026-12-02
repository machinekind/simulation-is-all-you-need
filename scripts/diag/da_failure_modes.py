"""Why does the Depth-Anything policy plateau? Per-episode outcome breakdown in sim, with ablations.
   .venv/bin/python scripts/diag/da_failure_modes.py runs/vast_da/latest.pt [episodes=24]"""
import sys, numpy as np
sys.path.insert(0, "scripts"); ck = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 24; sys.argv = ["x"]
from hw_eval import load_policy
from stacking.env import StackingEnv
from stacking.da_obs import DAProcessor
act = load_policy(ck)
dap = DAProcessor(px=act.da_px or 196)
e = StackingEnv(stage=1, obs_mode="depth", rand="full", viewpoint="wide", n_views=1, wrist=True, da=True, seed=0)
KEYS = ("proprio", "goal", "depth", "cam", "wrist", "kinect_rgb", "wrist_rgb")

def run(mode, horizon_mult=1):
    rows = []
    for s in range(N):
        o, _ = e.reset(seed=6600000 + s, options={"stage": 1, "vp_scale": 1.0, "no_in_hand": True})
        e.max_steps = e.max_steps * horizon_mult
        first_grasp, succ_t, grasps, dmin = None, None, 0, 9.0
        held_prev = False
        for t in range(e.max_steps):
            p = dap.single({k: o[k] for k in KEYS})
            ob = {k: p[k] for k in ("proprio", "goal", "depth", "cam", "wrist")}
            if mode == "no_kinect": ob["depth"] = np.zeros_like(ob["depth"])
            if mode == "no_wrist": ob["wrist"] = np.zeros_like(ob["wrist"])
            o, r, term, trunc, info = e.step(act(ob))
            tcp = e.data.site_xpos[e.ids.tcp_site]
            cands = [i for i in range(e.n_total) if i not in e.stack]
            if cands:
                dmin = min(dmin, min(np.linalg.norm(e.data.xpos[e.ids.blocks[i]] - tcp) for i in cands))
            g = e.stats.grasps if hasattr(e.stats, "grasps") else 0
            if g > grasps and first_grasp is None: first_grasp = t
            grasps = g
            if e.stats.success and succ_t is None: succ_t = t
            if term or trunc: break
        rows.append({"success": bool(e.stats.success), "succ_t": succ_t, "first_grasp": first_grasp, "grasps": grasps,
                     "dmin_cm": dmin * 100, "drops": getattr(e.stats, "drops", 0), "steps": t + 1, "max_steps": e.max_steps})
    S = np.array([r["success"] for r in rows])
    G = np.array([r["grasps"] > 0 for r in rows])
    D = np.array([r["dmin_cm"] for r in rows])
    print(f"[{mode}, horizon x{horizon_mult}] success {S.mean():.0%} | grasped but no lift {(G & ~S).mean():.0%} | "
          f"never grasped {(~G).mean():.0%} (of which never within 3 cm of a block: {((~G) & (D > 3)).mean():.0%}) | "
          f"median first grasp step {np.median([r['first_grasp'] for r in rows if r['first_grasp'] is not None] or [-1]):.0f}, "
          f"median success step {np.median([r['succ_t'] for r in rows if r['succ_t'] is not None] or [-1]):.0f} of {rows[0]['max_steps']}", flush=True)
    return rows

run("full")
run("full", horizon_mult=2)
run("no_kinect")
run("no_wrist")
