"""Progress plot for a training run: success (all / with the block state blanked), curriculum dials, reward.
   .venv/bin/python scripts/diag/run_progress.py runs/vast_wr_grasp  ->  reports/progress_<run>.png"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

run = Path(sys.argv[1])
L = [json.loads(l) for l in open(run / "metrics.jsonl")]
st = np.array([r["steps"] for r in L]) / 1e6
succ = np.array([np.mean([v for k, v in r.items() if k.startswith("success_s") and v is not None] or [np.nan]) for r in L], float)
grasp = np.array([r.get("ep_grasps", np.nan) for r in L], float)
blank = np.array([r["success_blanked"] if r.get("success_blanked") is not None else np.nan for r in L], float)
def sm(x, k=10):
    out = np.full_like(x, np.nan)
    for i in range(len(x)):
        w = x[max(0, i - k + 1):i + 1]; w = w[~np.isnan(w)]
        out[i] = w.mean() if len(w) else np.nan
    return out
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
ax[0].plot(st, sm(succ), label="success (block-state hint as scheduled)")
ax[0].plot(st, sm(blank), label="success with hint BLANKED (deployable)")
ax[0].plot(st, sm(grasp), ":", label="grasps per episode")
ax[0].set_ylim(0, 1); ax[0].set_xlabel("M steps"); ax[0].legend(fontsize=8); ax[0].set_title("success rate (smoothed)")
ax[1].plot(st, [r["fade"] for r in L], label="block-state fade (1 = gone)")
ax[1].plot(st, [r["vp_scale"] for r in L], label="Kinect viewpoint range")
ax[1].set_ylim(-0.02, 1.02); ax[1].set_xlabel("M steps"); ax[1].legend(fontsize=8); ax[1].set_title("curriculum dials")
ax[2].plot(st, sm(np.array([r["reward_mean"] for r in L], float))); ax[2].set_xlabel("M steps"); ax[2].set_title("mean reward per step")
fig.suptitle(f"{run.name}: {st[-1]:.2f}M steps, {L[-1]['sps']:.0f} steps/s", fontsize=10)
plt.tight_layout()
out = Path("reports") / f"progress_{run.name}.png"
plt.savefig(out, dpi=80)
last = L[-1]
print(f"{run.name}: {st[-1]:.2f}M steps | success {sm(succ)[-1]:.2f} | blanked {sm(blank)[-1]:.2f} | grasps/ep {sm(grasp)[-1]:.2f} | fade {last['fade']:.2f} | vp {last['vp_scale']:.2f} -> {out}")
