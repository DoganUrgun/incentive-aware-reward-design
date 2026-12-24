"""Replay a Foraging reward on recorded development transitions only.

Import with the study's code directory on sys.path. No policy is run or changed.
"""
import math

import numpy as np

from incentive_aware.rewards import ProgramReward, clip_abs, evaluate_terms


def _development(data):
    provenance = data.get("provenance", {})
    splits = (provenance.get("split"), data.get("split"), data.get("evaluation_split"))
    trace = str(data.get("source_trace", "")).lower().replace("\\", "/").split("/")
    if any(s not in (None, "development") for s in splits) or {"final", "heldout"} & set(trace):
        raise ValueError("Foraging diagnostics require development data")
    if not str(provenance.get("task", "lbf")).startswith("lbf"):
        raise ValueError("Expected a Foraging trace")


def _summarize(values):
    n = len(values)
    if not n:
        return {"agent_steps": 0}
    shaping, learner = zip(*values)
    return {
        "agent_steps": n,
        "mean_shaping": round(math.fsum(shaping) / n, 6),
        "mean_learner": round(math.fsum(learner) / n, 6),
        "positive_fraction": round(sum(x > 1e-8 for x in learner) / n, 5),
        "negative_fraction": round(sum(x < -1e-8 for x in learner) / n, 5),
    }


def analyze(rows, source):
    """Return agent-level immediate credit. Group memberships can overlap."""
    if isinstance(rows, dict):
        _development(rows)
        rows = rows["transitions"]
    if not rows:
        raise ValueError("Provide recorded Foraging transitions")
    reward = ProgramReward(source, clip_abs("lbf"))
    groups = {name: [] for name in (
        "intermediate_load", "final_load", "failed_load",
        "toward_when_agree", "toward_when_disagree", "toward_nearest_loss",
        "nearest_gain_target_loss", "nearest_gain_joint_loss",
        "nearest_gain_target_loss_joint_loss",
    )}
    seeds = set()
    for row in rows:
        _development(row)
        if "source_training_seed" in row:
            seeds.add(int(row["source_training_seed"]))
        f = row["features"]
        # Match the trainer's feature selection, clipping and native reward split.
        names = reward.required_feature_names
        if names is None:
            names = f.keys()
        inputs = {k: np.asarray(f[k], dtype=float) for k in names if k in f}
        terms = evaluate_terms(reward.fn, inputs, 2, reward.clip_abs,
                               expected_names=reward.term_names)
        shaping = sum(terms.values(), np.zeros(2))
        native = float(f["task_reward"][0])
        if "task_reward" in row and not math.isclose(native, row["task_reward"], abs_tol=1e-7):
            raise ValueError("Inconsistent native reward")
        learner = shaping + native / 2

        # Collecting food changes the target set. A resulting distance jump
        # is not evidence that an agent moved away from its goal.
        if f["food_collected"][0] > 0:
            tag = "final_load" if f["food_remaining"][0] == 0 else "intermediate_load"
            for i in (0, 1):
                if f["successful_load"][i] > 0:
                    groups[tag].append((shaping[i], learner[i]))
            continue

        target = int(f["joint_target_id_before"][0])
        before = f[f"food_{target}_distance_before"]
        after = f[f"food_{target}_distance_after"]
        agree = f["nearest_food_id_before"][0] == f["nearest_food_id_before"][1]
        # Global progress can reflect a partner's move or a change of target.
        # Test the individual step against the original food slot separately.
        joint_loss = f["joint_target_progress"][0] < 0
        for i in (0, 1):
            credit = (shaping[i], learner[i])
            nearest = f["nearest_food_progress"][i]
            target_step = before[i] - after[i]
            if f["invalid_load"][i] > 0:
                groups["failed_load"].append(credit)
            if target_step > 0:
                groups["toward_when_agree" if agree else "toward_when_disagree"].append(credit)
                if nearest < 0:
                    groups["toward_nearest_loss"].append(credit)
            if nearest > 0 and target_step < 0:
                groups["nearest_gain_target_loss"].append(credit)
                if joint_loss:
                    groups["nearest_gain_target_loss_joint_loss"].append(credit)
            if nearest > 0 and joint_loss:
                groups["nearest_gain_joint_loss"].append(credit)

    return {
        "transitions": len(rows), "training_seeds": sorted(seeds),
        "groups": {name: _summarize(values) for name, values in groups.items()},
        "definition": (
            "Signs refer to learner reward (native/2 + clipped shaping). Agreement means "
            "same nearest food before the step. Toward/target loss uses distance to the "
            "pre-step minimax food. Joint loss means the best maximum distance across "
            "remaining foods worsened. Nearest gain/loss uses own nearest distance."
        ),
        "limitations": (
            "Overlapping observed agent-steps. Partner moves, ties, waiting and target "
            "switches can matter. Immediate credit does not predict policy return."
        ),
    }
