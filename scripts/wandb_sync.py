"""Live Weights & Biases charts for every training run, built from its metrics.jsonl.

All trainers (scripts/train.py, scripts/dagger.py, scripts/build_dagger.py) append one
JSON line per iteration to runs/<name>/metrics.jsonl. This script tails those files
(read-only, never touches the training) and logs every numeric key to W&B project
"simulation-is-all-you-need" (override with WANDB_PROJECT). Only live runs are uploaded: a run counts as live while its metrics.jsonl was
written in the last 30 min (past runs are skipped on purpose). A run stays open and updates
live while training writes; new runs appear automatically within one poll interval.

Credentials: put WANDB_API_KEY=... (and WANDB_BASE_URL=https://api.wandb.ai for a classic
wandb.ai account) in the repo's .env (git-ignored). This script loads WANDB_* lines from it;
variables already set in the shell win. `wandb login` also works instead.

Usage (from the repo root):
    scripts/wandb_dashboard.sh                         # same as below, in the background-friendly form
    .venv/bin/python scripts/wandb_sync.py             # live runs, poll every 30 s
    .venv/bin/python scripts/wandb_sync.py --runs 'mac_*'   # only matching run names
    .venv/bin/python scripts/wandb_sync.py --once      # upload live runs' logs so far, then exit
    .venv/bin/python scripts/wandb_sync.py --report    # (re)create the "Training progress" report

Naming: W&B run name = <start date>_<HHMM>_<run>, e.g. 2026-12-02_1822_mac_build_s0, so
sorting by name = by start date. Tag/job_type = trainer kind (build_dagger / dagger / ppo).
Metric names/grouping: tag_for(); plain-language glossary: DESC / PREFIX_DESC below; the glossary is put in each run's notes and in the report.
X axis: "steps" (env steps) when the record has it, else "data", else "it".
State (W&B run id + byte offset per run): runs/_wandb/state.json. W&B's own files: runs/_wandb/.
Load: one wandb service process and one open W&B run per live training; idle otherwise.
"""
import argparse
import fnmatch
import hashlib
import json
import math
import re
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"

LOSS_KEYS = {"bc", "geo", "wgeo", "build", "loss", "entropy"}
PERF_KEYS = {"sps", "roll_s", "beta", "std", "kl", "clipfrac", "bc_coef", "data", "it", "stage",
             "reverse_r", "vp_scale", "fade", "lr"}
SKIP_KEYS = {"steps"}


def tag_for(k):
    if k in SKIP_KEYS:
        return None
    m = re.match(r"(stu|pol)_c(\d+)_(.+)$", k)
    if m:
        return f"student_by_blocks/c{m[2]}_{m[3]}"
    m = re.match(r"exp_c(\d+)_(.+)$", k)
    if m:
        return f"expert_by_blocks/c{m[1]}_{m[2]}"
    if k.startswith(("stu_", "pol_")):
        return "student/" + k.split("_", 1)[1]
    if k.startswith("exp_"):
        return "expert/" + k[4:]
    if k in LOSS_KEYS or "loss" in k or k.startswith("aux_"):
        return "loss/" + k
    if k.startswith(("reward", "rc_", "success")) or k in ("placed_rate",):
        return "reward/" + k
    if k.startswith("ep_"):
        return "episode/" + k[3:]
    if k in PERF_KEYS or k.startswith("t_"):
        return "perf/" + k
    return "misc/" + k


# Shown under each chart (Scalars tab) / in the card's info tooltip (Time Series tab).
W = "Rolling window of the last 300 finished episodes."
DESC = {
    # build_dagger.py losses (lower = better)
    "loss/bc": "Behaviour-cloning loss: how far the student's actions are from the expert's labels. Main imitation loss; lower is better.",
    "loss/geo": "Aux loss: predict block geometry (privileged positions) from the Kinect features. Lower = encoder sees where blocks are.",
    "loss/wgeo": "Aux loss: predict block geometry from the wrist-camera features (masked to visible blocks). Lower is better.",
    "loss/build": "Aux loss on the temporal head: predict build-state labels (done / holding / progress) from the 3.1 s history. Lower is better.",
    "loss/loss": "Total training loss (dagger.py: BC loss on expert labels).",
    "loss/pi_loss": "PPO policy (clipped surrogate) loss. Sign/size are not a quality signal on their own.",
    "loss/v_loss": "PPO value-function regression loss.",
    "loss/entropy": "PPO policy entropy term (higher = more exploration).",
    # student / expert episode outcomes
    "student/complete": "Student success rate: episode ended with every pickable block stacked, then went home and held still. " + W + " THE headline metric.",
    "student/stop_ok": "Student ended the episode correctly (stopped at home, nothing held) -- task-level success flag. " + W,
    "student/premature": "Student went home and stopped while pickable blocks were still left (-5 penalty). " + W,
    "student/timeout": "Episode hit the step limit without the student declaring done. High = student wanders/circles. " + W,
    "student/collapse": "Tower fell over during the episode. " + W,
    "student/stacked": "Mean number of blocks the student added to the tower per episode. " + W,
    "student/aligned_of_placed": "Of blocks the student placed, fraction placed aligned on the tower. Empty until something is placed.",
    "student/n": "Episodes in the student window (caps at 300). Low early = rates are noisy.",
    "student/placed": "Fraction of episodes where the policy placed the block (dagger.py stage-2).",
    "student/aligned": "Fraction of episodes where the placed block was aligned (dagger.py stage-2).",
    "student/grasp": "Fraction of episodes with a successful grasp (dagger.py).",
    "student/eps": "Policy-driven episodes finished this iteration (dagger.py).",
    "expert/complete": "Scripted expert's success rate on the same scenes = ceiling for the student. " + W,
    "expert/stop_ok": "Expert ended the episode correctly. " + W,
    "expert/n": "Episodes in the expert window (caps at 300).",
    "expert/placed": "Expert place rate (dagger.py).",
    "expert/aligned": "Expert aligned-place rate (dagger.py).",
    # DAgger / speed
    "perf/beta": "DAgger mixing: probability an env is driven by the expert instead of the student. Decays over training; labels are always the expert's.",
    "perf/sps": "Env steps per second (training throughput on this machine).",
    "perf/roll_s": "Seconds spent collecting rollouts per iteration.",
    "perf/it": "Training iteration number.",
    "perf/data": "Expert-labelled samples collected so far (dagger.py).",
    "perf/std": "PPO action noise (mean std).",
    "perf/kl": "PPO approx KL between old and new policy per update; spikes = unstable updates.",
    "perf/clipfrac": "Fraction of PPO samples hitting the clip range.",
    "perf/stage": "PPO curriculum stage (promoted when success passes a threshold).",
    "reward/reward_mean": "PPO mean per-step reward over the rollout.",
    "reward/placed_rate": "PPO: fraction of recent episodes that placed a block.",
}
PREFIX_DESC = [
    (r"^student_by_blocks/c(\d+)_complete$", "Student success rate on episodes that started with {0} pickable blocks (4 = 4 or more). " + W),
    (r"^student_by_blocks/c(\d+)_n$", "Number of episodes in the window that started with {0} pickable blocks."),
    (r"^reward/success_s(\d+)$", "PPO success rate at curriculum stage {0}."),
    (r"^reward/rc_(.+)$", "PPO reward component '{0}', mean per episode."),
    (r"^episode/(.+)$", "PPO episode stat '{0}', mean over recent episodes."),
    (r"^perf/t_(.+)$", "Seconds per iteration spent in '{0}' (profiling)."),
    (r"^loss/aux_(.+)$", "Auxiliary loss '{0}' (geometry prediction from camera features). Lower is better."),
]


def describe(tag):
    if tag in DESC:
        return DESC[tag]
    for pat, txt in PREFIX_DESC:
        m = re.match(pat, tag)
        if m:
            return txt.format(*m.groups())
    return ""


def run_label(f):
    """'2026-12-02_1822_mac_build_s0': run start date first so TensorBoard's name sort is by date.

    Uses the metrics.jsonl creation time (stable while the run keeps appending)."""
    st = f.stat()
    t = getattr(st, "st_birthtime", st.st_mtime)
    return time.strftime("%Y-%m-%d_%H%M_", time.localtime(t)) + f.parent.name




def load_env(path=RUNS.parent / ".env"):
    """Put WANDB_* lines from the repo's .env into os.environ (already-set variables win)."""
    try:
        text = path.read_text()
    except FileNotFoundError:
        return
    except OSError as e:  # blocked (e.g. a sandboxed shell)
        print(f"[wandb_sync] can't read {path}: {e}", flush=True)
        return
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[7:].lstrip()
        k, sep, v = line.partition("=")
        k = k.strip()
        if sep and k.startswith("WANDB_") and k not in os.environ:
            os.environ[k] = v.strip().strip("'\"")


load_env()
import wandb  # noqa: E402

OUT = RUNS / "_wandb"
PROJECT = os.environ.get("WANDB_PROJECT", "simulation-is-all-you-need")
STATE = OUT / f"state_{PROJECT}.json"  # per project: a new project re-uploads live runs from the start
LIVE_S = 30 * 60  # a run whose log changed in the last 30 min counts as live


def kind_of(rec):
    if "stu_n" in rec or "stu_complete" in rec:
        return "build_dagger"
    if "pol_eps" in rec or "pol_placed" in rec:
        return "dagger"
    if "pi_loss" in rec or "reward_mean" in rec:
        return "ppo"
    return "other"


def to_log(rec):
    step = rec.get("steps", rec.get("data", rec.get("it")))
    if not isinstance(step, (int, float)):
        return None
    out = {"steps": step}
    for k, v in rec.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            continue
        t = tag_for(k)
        if t:
            out[t] = v
    return out


def glossary(tags):
    lines = [f"- **{t}**: {d}" for t in sorted(tags) if (d := describe(t))]
    return "Metric glossary (auto-generated by scripts/wandb_sync.py):\n\n" + "\n".join(lines)


class Uploader:
    def __init__(self, f, state):
        self.f, self.name, self.label = f, f.parent.name, run_label(f)
        self.st = state.setdefault(self.label, {})
        if "id" not in self.st:
            self.st["id"] = "r" + hashlib.sha1(self.label.encode()).hexdigest()[:12]
            self.st["offset"] = 0
        self.run, self.tags = None, set()

    def read_new(self):
        size = self.f.stat().st_size
        if size < self.st["offset"]:  # log replaced -> start a fresh W&B run
            self.close()
            self.st.update(id="r" + hashlib.sha1(f"{self.label}{time.time()}".encode()).hexdigest()[:12], offset=0)
        if size == self.st["offset"]:
            return []
        with open(self.f, "rb") as fh:
            fh.seek(self.st["offset"])
            chunk = fh.read(size - self.st["offset"])
        end = chunk.rfind(b"\n") + 1
        recs = []
        for line in chunk[:end].splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if isinstance(r, dict):
                recs.append(r)
        self.pending_end = self.st["offset"] + end
        return recs

    def open(self, first):
        cfg_file = self.f.parent / "config.json"
        try:
            cfg = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
        except ValueError:
            cfg = {}
        kind = kind_of(first)
        self.run = wandb.init(project=PROJECT, id=self.st["id"], name=self.label, resume="allow",
                              dir=str(OUT), job_type=kind, tags=[kind], group=kind,
                              config={"run_dir": f"runs/{self.name}", **(cfg if isinstance(cfg, dict) else {})},
                              reinit="create_new", settings=wandb.Settings(silent=True, console="off",
                                                                         x_disable_stats=True))
        self.run.define_metric("steps")
        self.run.define_metric("*", step_metric="steps")

    def push(self, recs):
        if not recs:
            return 0
        if self.run is None:
            self.open(recs[0])
        n = 0
        for r in recs:
            d = to_log(r)
            if d:
                self.run.log(d)
                self.tags.update(k for k in d if k != "steps")
                n += 1
        if self.tags and self.run.notes != (g := glossary(self.tags)):
            self.run.notes = g
        self.st["offset"] = self.pending_end
        return n

    def close(self):
        if self.run is not None:
            self.run.finish()
            self.run = None


def make_report():
    """Live 'Training progress' report: charts grouped by question, with the glossary inline."""
    import wandb_workspaces.reports.v2 as wr
    api = wandb.Api()
    ent = api.default_entity
    try:  # the project only exists after the first upload; create it so the report can point at it
        api.create_project(PROJECT, ent)
    except Exception as e:  # already exists
        if "exist" not in str(e).lower() and "conflict" not in str(e).lower():
            print(f"[wandb_sync] create_project: {e}", flush=True)
    P = lambda title, ys: wr.LinePlot(title=title, x="steps", y=ys, smoothing_factor=0.6)
    def md(tags):
        return wr.MarkdownBlock(text="\n".join(f"- **{t}**: {DESC[t]}" for t in tags if t in DESC))
    rs = [wr.Runset(entity=ent, project=PROJECT, name="all runs")]
    blocks = [
        wr.H1("Is the student learning?"),
        md(["student/complete", "expert/complete", "student/stop_ok", "student/n"]),
        wr.PanelGrid(runsets=rs, panels=[
            P("Success: student vs expert (complete)", ["student/complete", "expert/complete"]),
            P("Stopped correctly: student vs expert", ["student/stop_ok", "expert/stop_ok"]),
            P("Student success by # pickable blocks", [f"student_by_blocks/c{i}_complete" for i in range(5)]),
            P("Blocks stacked per episode", ["student/stacked"]),
        ]),
        wr.H1("How does the student fail?"),
        md(["student/timeout", "student/collapse", "student/premature"]),
        wr.PanelGrid(runsets=rs, panels=[P("Failure modes", ["student/timeout", "student/collapse", "student/premature"])]),
        wr.H1("Losses (lower is better)"),
        md(["loss/bc", "loss/geo", "loss/wgeo", "loss/build"]),
        wr.PanelGrid(runsets=rs, panels=[P("BC loss", ["loss/bc"]), P("Aux losses", ["loss/geo", "loss/wgeo", "loss/build"])]),
        wr.H1("Training speed / DAgger schedule"),
        md(["perf/sps", "perf/beta"]),
        wr.PanelGrid(runsets=rs, panels=[P("Env steps / s", ["perf/sps"]), P("DAgger beta (expert drives)", ["perf/beta"])]),
        wr.H1("PPO runs: reward"),
        md(["reward/reward_mean"]),
        wr.PanelGrid(runsets=rs, panels=[P("Mean reward", ["reward/reward_mean"]), P("Episode timeout", ["episode/timeout"])]),
    ]
    rep = wr.Report(entity=ent, project=PROJECT, title="Training progress",
                    description="Live charts from runs/*/metrics.jsonl with a plain-language glossary.", blocks=blocks)
    rep.save()
    print("report:", rep.url, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--interval", type=float, default=30.0)
    ap.add_argument("--runs", default="*", help="glob on run names")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--report", action="store_true", help="create the W&B report and exit")
    a = ap.parse_args()
    if a.report:
        return make_report()
    OUT.mkdir(parents=True, exist_ok=True)
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    ups = {}
    try:
        while True:
            now = time.time()
            files = [f for f in RUNS.glob("*/metrics.jsonl")
                     if not f.parent.name.startswith("_") and fnmatch.fnmatch(f.parent.name, a.runs)
                     and (now - f.stat().st_mtime < LIVE_S or run_label(f) in ups)]
            files.sort(key=lambda f: f.stat().st_mtime, reverse=True)  # live / newest first
            for f in files:
                live = now - f.stat().st_mtime < LIVE_S
                lab = run_label(f)
                up = ups.get(lab) or Uploader(f, state)
                n = up.push(up.read_new())
                STATE.write_text(json.dumps(state, indent=1))
                if n:
                    print(f"[wandb_sync] {time.strftime('%H:%M:%S')} {lab} +{n}", flush=True)
                if live and not a.once:
                    ups[lab] = up
                else:
                    up.close()
                    ups.pop(lab, None)
            if a.once:
                break
            time.sleep(a.interval)
    except KeyboardInterrupt:
        pass
    finally:
        for up in ups.values():
            up.close()
        STATE.write_text(json.dumps(state, indent=1))


if __name__ == "__main__":
    main()
