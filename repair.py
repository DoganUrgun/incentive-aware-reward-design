"""Replay the Forced Coordination worked example locally, with no model calls."""
import json
from statistics import mean
import subprocess
import sys

from run import ROOT, load_study, read_json, reward_source
from summarize import write
from incentive_aware.incentive_audit import build_recipe_panel, audit_recipe_preferences


def main():
    # The worked example used four proposals and two manual seeds. Its
    # development data are separate from the multi-search comparison.
    for options in ([], ["--methods","initial","--seeds","1","--output","runs/repair_parent"]):
        subprocess.run([sys.executable,"run.py","reproduce","repair",*options],check=True,cwd=ROOT)
    rows = []
    for seed,folder in enumerate(("repair","repair_parent")):
        job = ROOT/"runs"/folder/"development/initial"/f"seed_{seed}"
        trace = read_json(job/"summary.json")["final_eval"]["trace"]
        with (ROOT/trace["file"]).open(encoding="utf8") as f:
            header = json.loads(next(f))
            if header["provenance"]["split"] != "development":
                raise ValueError("Only development episodes may enter the example.")
            for line in f:
                item = json.loads(line)
                if item["episode"] >= 2:
                    break
                rows.append(item)

    bank = dict(transitions=rows,provenance=header["provenance"])
    panel = build_recipe_panel(bank)
    out = []
    for name,entry in load_study("repair")["methods"].items():
        job = ROOT/"runs/repair/development"/name/"seed_0"
        sample = read_json(job/"summary.json")["final_eval"]
        report = audit_recipe_preferences(reward_source(entry),panel)
        row = dict(program=name,task_return=sample["eval_task_score_mean"],
                   invalid_deliveries=sample["eval_invalid_deliveries_mean"])
        for kind in ("invalid_cooking","invalid_soup_pickup"):
            gaps = [c["interact_minus_stay_own_reward"] for c in report["cases"] if c["kind"]==kind]
            row[kind+"_count"] = len(gaps)
            row[kind+"_gap"] = mean(gaps) if gaps else ""
        out.append(row)
    output = ROOT/"runs/repair/report/repair.csv"
    write(output,out)
    print(output)


if __name__=="__main__":
    main()
