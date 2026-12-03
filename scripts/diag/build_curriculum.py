"""Block-count curriculum controller for scripts/build_dagger.py --curriculum FILE (runs beside the trainer).

Every --every steps (new checkpoint) it runs the from-home evaluation (scripts/diag/eval_build_student.py, 16
episodes per count) and promotes the trainer's scene mix when the gate passes:
  stage 1: 20 % empty, 70 % one block, 10 % two        -> promote at 1-block complete >= 50 % and empty stop >= 70 %
  stage 2: 15 / 25 / 50 / 10 % (0 / 1 / 2 / 3 blocks)  -> promote at 2-block complete >= 40 %
  stage 3: 10 / 15 / 25 / 50 %                          -> final
Writes FILE (read by the trainer every iteration) and logs every evaluation to runs/NAME/curriculum.jsonl.
Stops the whole run (touch runs/NAME.STOP) if 1-block from home is still < 25 % after --give-up steps.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STAGES = {1: [0.2, 0.7, 0.1], 2: [0.15, 0.25, 0.5, 0.1], 3: [0.1, 0.15, 0.25, 0.5]}


def write_stage(f, k):
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps({"stage": k, "pick_probs": STAGES[k]}))
    tmp.replace(f)


def latest_ckpt(run):
    c = sorted(run.glob("ckpt_*.pt"))
    return (int(c[-1].stem.split("_")[1]), c[-1]) if c else (0, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--file", required=True)
    ap.add_argument("--every", type=int, default=100_000)
    ap.add_argument("--give-up", type=int, default=300_000, help="steps after the start")
    ap.add_argument("--envs", type=int, default=6)
    ap.add_argument("--action-stop", action="store_true", help="gate evals with action-head stopping (not the build-head rule)")
    args = ap.parse_args()
    run, f = ROOT / "runs" / args.name, Path(args.file)
    stage = 1
    write_stage(f, stage)
    run.mkdir(parents=True, exist_ok=True)
    log = open(run / "curriculum.jsonl", "a")
    start, last = None, 0
    while not (run.parent / f"{args.name}.FINISHED").exists():
        steps, ck = latest_ckpt(run) if run.exists() else (0, None)
        if ck is None:
            time.sleep(60)
            continue
        start = start or steps
        if steps - last < args.every or steps - start < args.every:
            time.sleep(60)
            continue
        last = steps
        counts = {1: "0,1", 2: "0,1,2", 3: "0,1,2,3"}[stage]
        out = run / f"cur_eval_{steps}.json"
        subprocess.run([sys.executable, str(ROOT / "scripts/diag/eval_build_student.py"), "--ckpt", str(ck.relative_to(ROOT)),
                        "--episodes", "16", "--envs", str(args.envs), "--counts", counts, "--seed", "999",
                        "--out", str(out.relative_to(ROOT))] + (["--action-stop"] if args.action_stop else []),
                       cwd=ROOT, capture_output=True)
        try:
            pc = json.loads(out.read_text())["per_count"]
        except Exception as ex:
            log.write(json.dumps({"steps": steps, "error": str(ex)}) + "\n"); log.flush()
            continue
        g = lambda c, k: (pc.get(str(c)) or pc.get(c) or {}).get(k) or 0.0
        rec = {"steps": steps, "stage": stage, "empty_stop": g(0, "stop_ok"), "c1": g(1, "complete"), "c2": g(2, "complete"),
               "c3": g(3, "complete"), "stacked1": g(1, "stacked"), "stacked2": g(2, "stacked")}
        if stage == 1 and rec["c1"] >= 0.5 and rec["empty_stop"] >= 0.7:
            stage = 2
        elif stage == 2 and rec["c2"] >= 0.4:
            stage = 3
        rec["next_stage"] = stage
        if stage == 1 and steps - start >= args.give_up and rec["c1"] < 0.25:
            rec["give_up"] = True
            (run.parent / f"{args.name}.STOP").touch()
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(json.dumps(rec), flush=True)
        write_stage(f, stage)
        if rec.get("give_up"):
            return


if __name__ == "__main__":
    main()
