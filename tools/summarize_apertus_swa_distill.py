"""Summarize adaptation metrics, including teacher and checkpoint-reload consistency."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path


def summarize(root):
    report = {}
    for layout in ["all_swa-smoke", "all_swa", "uniform8", "uniform12"]:
        path = root / layout
        rows = []
        for file in sorted(path.glob("rank-*.jsonl")):
            for line in file.open():
                if not line.endswith("\n"):
                    break
                rows.append(json.loads(line))
        validation = [r for r in rows if r["event"] == "validation"]
        groups = defaultdict(list)
        teachers = defaultdict(list)
        for r in validation:
            assert all(math.isfinite(r[k]) for k in ["kl", "nll", "teacher_nll"])
            groups[(r["stage"],r["step"],r["length"],r["kind"],r["bucket"])].append(r)
            teachers[(r["group"],r["length"],r["bucket"])].append(r["teacher_nll"])
        metrics = []
        for key, values in sorted(groups.items()):
            metrics.append(dict(zip(["stage","step","length","kind","bucket"],key)) |
                           {"examples":len(values)} |
                           {k:sum(r[k] for r in values)/len(values) for k in ["kl","nll","teacher_nll"]})
        align_step = max((r["step"] for r in validation if r["stage"]=="align"),default=-1)
        before = {(r["group"],r["length"],r["bucket"]):r for r in validation if r["stage"]=="align" and r["step"]==align_step}
        after = {(r["group"],r["length"],r["bucket"]):r for r in validation if r["stage"]=="kl" and r["step"]==0}
        common = before.keys() & after.keys()
        report[layout] = {"complete":(path/"COMPLETE").exists(),
                          "train_steps":{stage:len({r["step"] for r in rows if r["event"]=="train" and r["stage"]==stage})
                                         for stage in ["align","kl"]},
                          "teacher_max_nll_drift":max((max(v)-min(v) for v in teachers.values()),default=None),
                          "reload_compared_cases":len(common),
                          "reload_max_kl_delta":max((abs(before[k]["kl"]-after[k]["kl"]) for k in common),default=None),
                          "reload_max_nll_delta":max((abs(before[k]["nll"]-after[k]["nll"]) for k in common),default=None),
                          "validation":metrics}
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    result=summarize(args.root)
    text=json.dumps(result,indent=2)+"\n"
    if args.output:
        args.output.write_text(text)
    print(text)
