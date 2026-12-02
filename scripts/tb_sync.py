"""Live TensorBoard charts for every training run, built from its metrics.jsonl.

All trainers (scripts/train.py, scripts/dagger.py, scripts/build_dagger.py) append one
JSON line per iteration to runs/<name>/metrics.jsonl. This script tails those files and
mirrors every numeric key into TensorBoard event files under runs/_tb/<date>_<name>/ (run start date first, so TensorBoard's
alphabetical run list is chronological; click the Run header to put newest on top), so a new
run shows up on its own within one poll interval -- no change to the trainers needed.
It only reads the logs; it never touches the running training.

Usage (from the repo root):
    scripts/tb_dashboard.sh                  # bridge + TensorBoard, http://localhost:6006
    .venv/bin/python scripts/tb_sync.py      # bridge only, polls every 30 s
    .venv/bin/python scripts/tb_sync.py --once            # convert once and exit
    .venv/bin/python scripts/tb_sync.py --runs 'mac_*'    # only matching run names
    .venv/bin/python scripts/tb_sync.py --rebuild         # wipe runs/_tb and redo

Charts (TensorBoard "Scalars" tab, tags grouped by prefix):
    loss/*      bc, geo, wgeo, build, loss, pi_loss, v_loss, aux_* ...
    student/*   stu_* / pol_* rates   (stu_cN_* -> student_by_blocks/cN_*)
    expert/*    exp_*
    reward/*    reward_mean, rc_* reward components, success_s* (PPO)
    episode/*   ep_* (PPO)
    perf/*      sps, roll_s, t_*, beta, std, kl, ...
Each chart carries a plain-language description (DESC below; Time Series: hover the
card's info icon, Scalars tab: shown under the chart). The "Custom Scalars" tab overlays student vs expert completion and per-block-count rates.

X axis = "steps" (env steps) when the record has it, else "data", else "it".
Cost: one stat() per run every poll, reads only appended bytes; idle CPU ~0.
State (byte offset per run) lives in runs/_tb/.offsets.json; if a metrics.jsonl
shrinks (run restarted from scratch) that run's charts are rebuilt.
"""
import argparse
import fnmatch
import json
import math
import re
import shutil
import time
from pathlib import Path

from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.summary.writer.event_file_writer import EventFileWriter

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = RUNS / "_tb"
STATE = OUT / ".offsets.json"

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


def layout_summary():
    """Custom Scalars layout: overlay student vs expert on one chart."""
    from tensorboard.compat.proto.summary_pb2 import SummaryMetadata
    from tensorboard.compat.proto.tensor_pb2 import TensorProto
    from tensorboard.compat.proto.tensor_shape_pb2 import TensorShapeProto
    from tensorboard.plugins.custom_scalar import layout_pb2
    C = layout_pb2.Chart
    M = layout_pb2.MultilineChartContent
    charts = [
        C(title="completion: student vs expert", multiline=M(tag=[r"^(student|expert)/complete$"])),
        C(title="stop_ok: student vs expert", multiline=M(tag=[r"^(student|expert)/stop_ok$"])),
        C(title="student completion by block count", multiline=M(tag=[r"^student_by_blocks/c\d+_complete$"])),
        C(title="student failure modes", multiline=M(tag=[r"^student/(timeout|collapse|premature)$"])),
        C(title="placed/aligned: student vs expert", multiline=M(tag=[r"^(student|expert)/(placed|aligned)$"])),
        C(title="losses", multiline=M(tag=[r"^loss/"])),
        C(title="reward", multiline=M(tag=[r"^reward/reward_mean$", r"^reward/success_s\d+$"])),
    ]
    layout = layout_pb2.Layout(category=[layout_pb2.Category(title="progress", chart=charts)])
    meta = SummaryMetadata(plugin_data=SummaryMetadata.PluginData(plugin_name="custom_scalars"))
    tensor = TensorProto(dtype="DT_STRING", string_val=[layout.SerializeToString()], tensor_shape=TensorShapeProto())
    return Summary(value=[Summary.Value(tag="custom_scalars__config__", tensor=tensor, metadata=meta)])


def run_label(f):
    """'2026-12-02_1822_mac_build_s0': run start date first so TensorBoard's name sort is by date.

    Uses the metrics.jsonl creation time (stable while the run keeps appending)."""
    st = f.stat()
    t = getattr(st, "st_birthtime", st.st_mtime)
    return time.strftime("%Y-%m-%d_%H%M_", time.localtime(t)) + f.parent.name


class RunSink:
    def __init__(self, name):
        self.dir = OUT / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.seen = set()  # tags whose description was already written (TB keeps the first one)
        self.w = EventFileWriter(str(self.dir), flush_secs=5)
        self.w.add_event(Event(wall_time=time.time(), step=0, summary=layout_summary()))

    def write(self, rec, wall):
        step = rec.get("steps", rec.get("data", rec.get("it", 0)))
        if not isinstance(step, (int, float)):
            return
        vals = []
        for k, v in rec.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                continue
            t = tag_for(k)
            if t:
                sv = Summary.Value(tag=t, simple_value=float(v))
                if t not in self.seen:
                    self.seen.add(t)
                    sv.metadata.summary_description = describe(t)
                    sv.metadata.display_name = t
                vals.append(sv)
        if vals:
            self.w.add_event(Event(wall_time=wall, step=int(step), summary=Summary(value=vals)))

    def close(self):
        self.w.close()


def sync(pattern, sinks, offsets):
    n_new = 0
    for f in sorted(RUNS.glob("*/metrics.jsonl")):
        name = f.parent.name
        if name.startswith("_") or not fnmatch.fnmatch(name, pattern):
            continue
        label = run_label(f)
        size = f.stat().st_size
        off = offsets.get(label, 0)
        if size < off:  # file was truncated / replaced -> rebuild this run
            if label in sinks:
                sinks.pop(label).close()
            shutil.rmtree(OUT / label, ignore_errors=True)
            off = 0
        if size == off:
            continue
        if label not in sinks:
            sinks[label] = RunSink(label)
        wall = f.stat().st_mtime
        with open(f, "rb") as fh:
            fh.seek(off)
            chunk = fh.read(size - off)
        end = chunk.rfind(b"\n") + 1  # only complete lines; partial tail waits for next poll
        for line in chunk[:end].splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict):
                sinks[label].write(rec, wall)
                n_new += 1
        offsets[label] = off + end
        sinks[label].w.flush()
    return n_new


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--interval", type=float, default=30.0, help="poll period in seconds")
    ap.add_argument("--runs", default="*", help="glob on run names (e.g. 'mac_*')")
    ap.add_argument("--once", action="store_true", help="convert what is there and exit")
    ap.add_argument("--rebuild", action="store_true", help="delete runs/_tb first")
    a = ap.parse_args()
    if a.rebuild:
        shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True, exist_ok=True)
    offsets = json.loads(STATE.read_text()) if STATE.exists() else {}
    # runs whose event dir vanished get rebuilt from the start
    offsets = {k: v for k, v in offsets.items() if (OUT / k).is_dir()}
    sinks = {}
    try:
        while True:
            n = sync(a.runs, sinks, offsets)
            STATE.write_text(json.dumps(offsets))
            if n:
                print(f"[tb_sync] {time.strftime('%H:%M:%S')} +{n} records", flush=True)
            if a.once:
                break
            time.sleep(a.interval)
    except KeyboardInterrupt:
        pass
    finally:
        for s in sinks.values():
            s.close()


if __name__ == "__main__":
    main()
