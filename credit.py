"""Check both placement allocations on each recorded terminal transition.

Run this after the two credit studies, using the default output directories.
It performs no training. The team check compares saved actor parameters.
"""
import hashlib
import json

import numpy as np

from run import ROOT, load_study, read_json, reward_source
from summarize import write
from incentive_aware.rewards import ProgramReward, evaluate_terms


def replay(path, trace, programs, active):
    """Keep the observed action and state fixed. Change the reward allocation."""
    digest = hashlib.sha256()
    names = programs[0].required_feature_names | programs[1].required_feature_names
    steps = placements = changes = 0
    largest = 0.0
    with path.open("rb") as f:
        header = next(f)
        digest.update(header)
        episodes = len(json.loads(header)["episode_outcomes"])
        for line in f:
            digest.update(line)
            row = json.loads(line)
            features = row["features"]
            inputs = {name:np.asarray(features[name],dtype=float) for name in names}
            vectors = [sum(evaluate_terms(p.fn,inputs,2,p.clip_abs).values(),np.zeros(2)) for p in programs]
            if not np.allclose(vectors[active],row["shaping_by_agent"],rtol=0,atol=1e-6):
                raise ValueError("Recorded and reconstructed shaping differ")
            largest = max(largest,abs(vectors[0].sum()-vectors[1].sum()))
            changes += int(np.max(abs(vectors[0]-vectors[1]))>1e-6)
            for item in ("onion","tomato"):
                placements += sum(features["event_viable_"+item+"_potting"])
            steps += 1
    if digest.hexdigest()!=trace["sha256"] or steps!=trace["transitions"] or steps!=episodes*400:
        raise ValueError("Incomplete transition file")
    return dict(steps=steps,changed_steps=changes,largest_team_difference=largest,
                viable_placements_per_episode=placements/episodes)


def main():
    records = []
    for name in ("credit_individual","credit_team"):
        config = load_study(name)
        for cost in (["on","off"] if name=="credit_individual" else ["on"]):
            labels = ["shared_"+cost,"self_"+cost]
            programs = [ProgramReward(reward_source(config["methods"][key]),clip_abs=8) for key in labels]
            for seed in config["seeds"]:
                jobs = [read_json(ROOT/"runs"/name/"final"/key/f"seed_{seed}"/"summary.json") for key in labels]
                identical = jobs[0]["checkpoint"]["actor_sha256"] == jobs[1]["checkpoint"]["actor_sha256"]
                for i,job in enumerate(jobs):
                    trace = job["final_eval"]["trace"]
                    path = ROOT/trace["file"].replace("\\","/")
                    measures = replay(path,trace,programs,i)
                    records.append(dict(study=name,seed=seed,allocation=labels[i],
                                        identical_actor_files=identical,**measures))
                print(name,cost,seed,flush=True)
    output = ROOT/"runs/credit_replay.csv"
    write(output,records)
    print(output)


if __name__=="__main__":
    main()
