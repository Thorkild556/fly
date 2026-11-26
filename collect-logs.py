"""collect-logs.py: gather the loss curves from run-tests.py logs into one table.

    .venv/bin/python collect-logs.py results-protocol

Reads <dir>/logs/*.log and writes <dir>/loss_curves.csv with one row per
logged step (every 100 steps):

    algorithm, dataset, target, seed, step, loss, struct_feat, constraint

The run identity comes from the @@RESULT@@ line that run-tests.py writes at
the end of every log; logs without it (crashed or unfinished runs) are
skipped.  Everything else in the logs is either already in results.csv or
progress output.  dense-LA and Fugal print no per-step loss, so they have no
rows here.
"""
import csv
import json
import re
import sys
from pathlib import Path

STEP = re.compile(r"step=\s*(\d+)\s+loss=(\S+)\s+struct\+feat=(\S+)\s+constraint=(\S+)")
FIELDS = ["algorithm", "dataset", "target", "seed", "step", "loss", "struct_feat", "constraint"]


def main(out_dir):
    out_dir = Path(out_dir)
    rows, skipped = [], []
    for log in sorted((out_dir / "logs").glob("*.log")):
        text = log.read_text(errors="replace")
        result = next((line.split("@@RESULT@@", 1)[1] for line in text.splitlines()
                       if line.startswith("@@RESULT@@")), None)
        if result is None:
            skipped.append(log.name)
            continue
        r = json.loads(result)
        key = [r["algorithm"], r["dataset"], r["target"], r["seed"]]
        rows += [key + list(m.groups()) for m in STEP.finditer(text)]

    path = out_dir / "loss_curves.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(rows)
    print(f"{len(rows)} rows -> {path}")
    if skipped:
        print(f"skipped {len(skipped)} logs without a result: {', '.join(skipped)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results-protocol")
