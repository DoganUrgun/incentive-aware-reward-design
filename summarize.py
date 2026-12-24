"""Aggregate episode scores without pooling searches or training seeds."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import math
import re

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def write(path, records):
    if records:
        with path.open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)


def checkpoint_metrics(job, name, identity):
    from incentive_aware.checkpoints import read_assessment
    metrics, receipt = read_assessment(job/"assessments"/name)
    if receipt["identity"]["job_identity"] != identity:
        raise ValueError("Checkpoint belongs to another policy")
    return metrics


def inspect_policy(job, request, label, seed):
    """A training run provides one or two endpoints plus periodic assessments."""
    summary = read(job/"summary.json")
    cfg = summary["config"]
    expected_seed = request["evaluation"]["seed_base"] + seed*request["evaluation"]["seed_multiplier"]
    if not (summary["status"] == "complete" and cfg["seed"] == seed
            and cfg["eval_seed"] == expected_seed and cfg["task"] == request["task"]
            and summary["source_sha256"] == request["reward_hashes"][label]):
        raise ValueError("Missing or mismatched policy in " + str(job))

    progress = job/summary["attempt_directory"]/"progress.csv"
    with progress.open(encoding="utf8", newline="") as f:
        curve = {int(r["update"]):float(r["eval_task_score_mean"]) for r in csv.DictReader(f)
                 if r["evaluation_performed"]=="True"}
    if sorted(curve) != list(range(1,cfg["iterations"],cfg["eval_every"])) + [cfg["iterations"]]:
        raise ValueError("Incomplete progress record")

    metrics = {}
    for update in request["evaluation"]["checkpoints"]:
        if update == cfg["iterations"]:
            sample = summary["final_eval"]
        else:
            sample = checkpoint_metrics(job, f"update_{update:06d}", summary["job_identity"])
            if request["study_id"] == "fc":
                # B lies between scheduled updates 181 and 201. Score its
                # saved actor on the original five monitoring episodes too.
                periodic = checkpoint_metrics(job,"curve_B",summary["job_identity"])
                if periodic["evaluation_seed"] != expected_seed+update*1000 or periodic["evaluation_episodes"] != 5:
                    raise ValueError("Wrong midpoint monitoring sample")
                curve[update] = periodic["eval_task_score_mean"]

        episodes = sample["eval_episode_outcomes"]
        if not (sample["training_update"] == update and sample["evaluation_seed"] == expected_seed+1234567
                and len(episodes) == request["evaluation"]["episodes"]
                and all(ep["seed"] == expected_seed+1244567+i and ep["done"]
                        for i,ep in enumerate(episodes))):
            raise ValueError("Incomplete endpoint or incorrect episode seeds")
        scores = np.array([ep["task_return"] for ep in episodes], dtype=float)
        measures = {"return":scores.mean()}
        if request["task"].startswith("lbf"):
            measures["completion_pct"] = 100*(scores >= 1-1e-6).mean()
        if update in curve and update > 1:
            points = sorted(u for u in curve if u<=update)
            area = math.fsum((b-a)*(curve[a]+curve[b])/2 for a,b in zip(points,points[1:]))
            measures["curve_mean"] = area/(update-1)
        metrics[update] = (measures, sample.get("native_events",{}))
    return metrics,curve


def groups(methods):
    """Search numbers identify independent programs for a given condition."""
    grouped = defaultdict(list)
    for name in methods:
        grouped[re.sub(r"_[123]$", "", name)].append(name)
    return {key:sorted(names) for key,names in grouped.items()}


def report_name(study, method):
    if study == "aa":
        return {"agent_incentive": "agent_incentive_unmodified",
                "adjusted": "agent_incentive_post_selection"}.get(method, method)
    return method


def intervals(study, values):
    """Bootstrap ten matched policy seeds and three reward searches."""
    if study.startswith("credit_"):
        from itertools import product
        contrasts = []
        for a,b in [("shared","private"),("shared_on","self_on"),
                    ("shared_off","self_off"),("shared_on","shared_off")]:
            if a in values and b in values:
                delta = (values[a]-values[b])[0]
                if len(delta)!=5:
                    continue
                low,high = np.quantile(np.mean(list(product(delta,repeat=5)),axis=1),[.025,.975])
                contrasts.append(dict(method=a,reference=b,difference=delta.mean(),
                                      ci95_low=low,ci95_high=high))
        return contrasts
    if study.endswith("_controls") and {"manual_diagnostic","manual"} <= set(values):
        delta = (values["manual_diagnostic"]-values["manual"])[0]
        rng = np.random.default_rng(20261216)
        low,high = np.quantile(delta[rng.integers(10,size=(20000,10))].mean(axis=1),[.025,.975])
        return [dict(method="manual_diagnostic",reference="manual",difference=delta.mean(),
                     ci95_low=low,ci95_high=high)]
    if study not in ("fc","aa","lbf"):
        return []
    order = ["native_only","manual","eureka_pattern","agent_ordinary","agent_incentive"]
    if not all(key in values and values[key].shape == ((1 if i<2 else 3),10)
               for i,key in enumerate(order)):
        return []
    n = 20000
    draws = {}
    if study == "fc":
        # The FC design pairs both search indices and policy seeds. Reproduce
        # the sequence of draws after the policy-only bootstrap.
        rng = np.random.default_rng(20261216)
        rng.integers(10,size=(n,10))
        programs = rng.integers(3,size=(n,3,1))
        seeds = rng.integers(10,size=(n,1,10))
        for name in order:
            matrix = values[name]
            draws[name] = matrix[programs if len(matrix)>1 else 0,seeds].mean(axis=(1,2))
    else:
        # AA and Foraging resample each method's searches independently.
        rng = np.random.default_rng(20261221)
        seeds = rng.integers(10,size=(n,1,10))
        for name in order:
            matrix = values[name]
            programs = rng.integers(len(matrix),size=(n,len(matrix),1))
            draws[name] = matrix[programs,seeds].mean(axis=(1,2))
            # Keep each adjusted AA program paired with its selected parent.
            if study == "aa" and name == "agent_incentive" and "adjusted" in values and values["adjusted"].shape == (3,10):
                draws["adjusted"] = values["adjusted"][programs,seeds].mean(axis=(1,2))

    result = []
    for method in ("agent_incentive","adjusted"):
        if method in draws:
            for reference in order:
                if method != reference:
                    low, high = np.quantile(draws[method]-draws[reference],[.025,.975])
                    result.append(dict(method=report_name(study, method), reference=report_name(study, reference),
                                       difference=values[method].mean()-values[reference].mean(),
                                       ci95_low=low, ci95_high=high))
    return result


def summarize_run(directory):
    directory = Path(directory)
    request = read(directory/"request.json")
    seeds = sorted(request["seeds"])
    methods = request["methods"]
    cached = {}
    measures = defaultdict(dict)
    policies, curves, events = [], [], []
    for label in methods:
        for seed in seeds:
            key = request["reward_hashes"][label], seed
            if key not in cached:
                job = directory/request["training"]["split"]/label/f"seed_{seed}"
                cached[key] = inspect_policy(job,request,label,seed)
            metrics, curve = cached[key]
            for u,y in curve.items():
                curves.append(dict(program=label,seed=seed,update=u,transitions=u*2048,return_mean=y))
            for update,(scores,behavior) in metrics.items():
                budget = "B" if update==200 else "2B"
                for metric,y in scores.items():
                    measures[budget,metric][label,seed] = y
                    policies.append(dict(program=label,seed=seed,budget=budget,metric=metric,value=y))
                for metric,record in behavior.items():
                    events.append(dict(program=label,seed=seed,budget=budget,metric=metric,
                                       events_per_episode=record["episode_mean"]))

    table, contrasts = [], []
    for (budget,metric),scores in measures.items():
        matrices = {}
        for method, programs in groups(methods).items():
            sample = np.array([[scores[name,s] for s in seeds] for name in programs])
            matrices[method] = sample
            # Fixed programs vary across seeds. For a search condition we
            # average its policy seeds first and then measure search spread.
            searched = any(re.search(r"_[123]$",name) for name in programs)
            units = sample.mean(axis=1) if searched else sample[0]
            sd_unit = "search" if searched else "seed"
            if method == "adjusted":
                sd_unit = "parent_search"
            table.append(dict(method=report_name(request["study_id"], method),budget=budget,metric=metric,mean=units.mean(),
                              sample_sd=units.std(ddof=1) if len(units)>1 else "",
                              sd_unit=sd_unit,programs=len(programs),
                              seeds_per_program=len(seeds)))
        if seeds == sorted(read(Path(__file__).parent/"configs"/(request["study_id"]+".json"))["seeds"]):
            for row in intervals(request["study_id"],matrices):
                contrasts.append(dict(budget=budget,metric=metric,**row))

    folder = directory/"report"
    folder.mkdir(exist_ok=True)
    write(folder/"summary.csv",table)
    write(folder/"per_seed.csv",policies)
    write(folder/"curves.csv",curves)
    write(folder/"contrasts.csv",contrasts)
    write(folder/"events.csv",events)
