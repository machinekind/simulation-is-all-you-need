"""Plateau check for a training run (used by the sync loop to stop runs that stopped improving).
   python scripts/diag/plateau.py runs/<name> [--stage 2] [--window 1e6] [--min-steps 3e6] [--gain 0.02]
Compares the mean success (rolling 200-episode success of the stage) and placement rate over the newest
`window` steps with the window before it. Prints one status line; exit code 3 = plateau (both gains < `gain`)."""
import argparse
import json
import sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--stage", type=int, default=2)
ap.add_argument("--window", type=float, default=1e6)
ap.add_argument("--min-steps", type=float, default=3e6)
ap.add_argument("--gain", type=float, default=0.02)
a = ap.parse_args()
rows = [json.loads(l) for l in open(f"{a.run}/metrics.jsonl") if l.strip()]
st = np.array([r["steps"] for r in rows], float)
succ = np.array([r.get(f"success_s{a.stage}") if r.get(f"success_s{a.stage}") is not None else np.nan for r in rows])
plc = np.array([r.get("placed_rate") if r.get("placed_rate") is not None else np.nan for r in rows])
s0 = st[0]
end = st[-1]
w2 = st > end - a.window
w1 = (st > end - 2 * a.window) & ~w2
m = lambda x, w: float(np.nanmean(x[w])) if np.isfinite(x[w]).any() else float("nan")
s1, s2, p1, p2 = m(succ, w1), m(succ, w2), m(plc, w1), m(plc, w2)
done = end - s0
line = (f"{done / 1e6:.2f}M steps (sps {rows[-1]['sps']:.0f}): success {s1:.3f} -> {s2:.3f}, placed {p1:.3f} -> {p2:.3f} "
        f"(previous -> newest {a.window / 1e6:.1f}M)")
flat = done >= a.min_steps and not (s2 - s1 >= a.gain or p2 - p1 >= a.gain)
print(("PLATEAU " if flat else "ok ") + line)
sys.exit(3 if flat else 0)
