"""Summarise real-robot trial labels: counts, success rates with Wilson 95 % intervals, interventions, faults.

  .venv/bin/python scripts/hw_report.py            # held-out trials (pilot trials listed separately)
Hardware faults and operator aborts are reported separately from task failures; they are NOT silently
dropped: the headline rate counts every attempted trial, and a second rate excludes hardware faults.
"""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from stacking import ROOT  # noqa: E402


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0, c - h), 3), round(min(1, c + h), 3)]


def main():
    out = {}
    for split in ("pilot", "heldout"):
        f = ROOT / "data" / "hw_eval" / split / "labels.jsonl"
        if not f.exists():
            continue
        by = defaultdict(list)
        for line in f.read_text().splitlines():
            r = json.loads(line)
            by[r["stage"]].append(r)
        for stage, rs in by.items():
            c = Counter(r["outcome"] for r in rs)
            n = len(rs)
            k = c["aligned_success"]
            n_nf = n - c["hardware_fault"]
            out[f"{split}/{stage}"] = {
                "attempts": n, "outcomes": dict(c), "aligned_success_rate": k / n, "ci95": wilson(k, n),
                "stable_incl_misaligned_rate": (k + c["stable_misaligned"]) / n,
                "rate_excluding_hardware_faults": (k / n_nf) if n_nf else None, "ci95_excl_hw": wilson(k, n_nf),
                "interventions_total": sum(r["interventions"] for r in rs),
                "safety_stops": sum(1 for r in rs if r.get("safety_stop"))}
    if not out:
        print("no hardware trials recorded yet (data/hw_eval/*/labels.jsonl)")
        return
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "hw_eval.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
