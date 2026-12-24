"""Read-only development diagnostics for Asymmetric Advantages.

Use recorded_behavior(rows) to describe the policies that produced the rows.
Use analyze(rows, source) to also evaluate a shaping program on those states.
For several edits on a fixed bank, reuse prepare(rows) with analyze_prepared.
The caller supplies recorded development transitions and the project imports.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import hashlib

import numpy as np

from incentive_aware.environments import make_environment
from incentive_aware.rewards import (
    ProgramReward, RESERVED_TERM, clip_abs, evaluate_terms, features_from_info,
)


TASK = "asymmetric_advantages"
CLIP = clip_abs(TASK)
HORIZON = 400
STAY = 4


def _check_development(row):
    provenance = row.get("provenance", {})
    for split in (provenance.get("split"), row.get("split"), row.get("evaluation_split")):
        if split is not None and split != "development":
            raise ValueError("Expected development transitions")
    path = str(row.get("source_trace", "")).lower().replace("\\", "/").split("/")
    if {"final", "heldout", "held_out", "test"} & set(path):
        raise ValueError("Expected development transitions")
    if provenance.get("task", TASK) != TASK:
        raise ValueError("Expected an Asymmetric Advantages transition")


def _transitions(rows):
    if isinstance(rows, dict):
        _check_development(rows)
        return rows["transitions"]
    return rows


def _event(features, chef):
    """Count each interaction once, even if a premature start is also invalid."""
    def active(name):
        return features[name][chef] > 0

    if active("event_potting_onion") or active("event_potting_tomato"):
        if active("faced_pot_recipe_valid_after"):
            return "placement_completing"
        if active("faced_pot_can_complete_after"):
            return "placement_progress"
        return "placement_other"
    if active("event_valid_cooking_start"):
        return "valid_start"
    if active("event_premature_cooking_start"):
        return "premature_start"
    if active("event_invalid_cooking_start"):
        return "other_invalid_start"
    if active("event_useful_dish_pickup"):
        return "useful_dish"
    if active("event_valid_soup_pickup"):
        return "valid_pickup"
    if active("event_invalid_soup_pickup"):
        return "pot_clearance"
    if active("event_valid_delivery"):
        return "valid_delivery"
    if active("event_invalid_delivery"):
        return "invalid_delivery"
    return None


def recorded_behavior(rows):
    """Summarize one or more traces, including partial episodes in a fixed bank.

    The arrays hold counts for each chef, with no preset roles. Overlap is
    computed within episodes so swapping roles between games does not inflate it.
    """
    counts = Counter()
    by_episode = defaultdict(Counter)
    occurrence = Counter()
    steps = 0
    for row in _transitions(rows):
        _check_development(row)
        steps += 1
        identity = (row.get("source_trace"), row.get("source_training_seed"),
                    row.get("episode_seed"), row["episode"])
        # Multiple traces can reuse the same episode seed and index.
        if row.get("step") == 0:
            occurrence[identity] += 1
        episode_counts = by_episode[identity, occurrence[identity]]
        for chef in (0, 1):
            event = _event(row["features"], chef)
            if event is not None:
                key = "placements" if event.startswith("placement_") else event
                counts[key, chef] += 1
                episode_counts[key, chef] += 1
    if not steps:
        raise ValueError("A nonempty development trace is required")

    def pair(name):
        return [counts[name, chef] for chef in (0, 1)]

    overlap = []
    for data in by_episode.values():
        placed = sum(data["placements", i] for i in (0, 1))
        delivered = sum(data["valid_delivery", i] for i in (0, 1))
        if placed and delivered:
            overlap.append(sum(min(data["placements", i] / placed, data["valid_delivery", i] / delivered)
                               for i in (0, 1)))
    return {
        "transitions": steps, "episodes": len(by_episode),
        "placements_by_chef": pair("placements"), "starts_by_chef": pair("valid_start"),
        "useful_dishes_by_chef": pair("useful_dish"), "pickups_by_chef": pair("valid_pickup"),
        "deliveries_by_chef": pair("valid_delivery"), "invalid_deliveries_by_chef": pair("invalid_delivery"),
        "deliveries_per_400_steps": round(HORIZON * sum(pair("valid_delivery")) / steps, 4),
        "placement_delivery_overlap": round(sum(overlap) / len(overlap), 4) if overlap else None,
        "overlap_episodes": len(overlap),
        "meaning": ("Recorded counts. Starts, pickups and deliveries count valid orders. "
                    "Mean within-episode overlap in placement and delivery shares, "
                    "0 for separate roles, 1 for equal shares, excluding missing roles."),
    }


def prepare(rows):
    """Replay only the waiting branch. The factual branch comes from the trace."""
    rows = list(_transitions(rows))
    behavior = recorded_behavior(rows)
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedState

    env = make_environment(TASK, horizon=HORIZON, record_states=False)
    comparisons = defaultdict(list)
    try:
        env.reset(seed=0)
        for index, row in enumerate(rows):
            for chef in (0, 1):
                event = _event(row["features"], chef)
                if event is None:
                    continue
                before = row.get("state_before", row.get("reward_state_before"))
                if before is None or "actions" not in row:
                    raise ValueError("Counterfactual replay needs recorded states and joint actions")
                env.env.state = OvercookedState.from_dict(copy.deepcopy(before))
                actions = list(row["actions"])
                actions[chef] = STAY  # Keep the partner's actual action, including simultaneous work.
                _, task, _, info = env.step(actions)
                wait = features_from_info(task, info)
                task_each = (float(row["task_reward"]) - float(task)) / 2
                comparisons[index].append((event, chef, wait, task_each))
    finally:
        env.close()
    return behavior, [row["features"] for row in rows], comparisons


def _shaping(program, recorded):
    # Match the learner's feature selection, term validation and clipping.
    names = program.required_feature_names
    keys = recorded if names is None else names
    features = {key: np.asarray(recorded[key], dtype=float) for key in keys if key in recorded}
    terms = evaluate_terms(program.fn, features, 2, CLIP, expected_names=program.term_names)
    shaped = sum(terms.values(), np.zeros(2))
    return shaped, terms[RESERVED_TERM]


def analyze_prepared(prepared, source):
    """Evaluate immediate marginal credit without fitting or changing a policy."""
    behavior, recorded, comparisons = prepared
    program = ProgramReward(source, clip_abs=CLIP)
    credits = defaultdict(list)
    clipped = 0
    for i, features in enumerate(recorded):
        actual, correction = _shaping(program, features)
        clipped += int(np.count_nonzero(correction))
        for event, chef, wait_features, task_each in comparisons.get(i, ()):
            waiting, wait_correction = _shaping(program, wait_features)
            gap = actual - waiting + task_each
            clip_change = correction - wait_correction
            credits[event].append((gap[chef], gap[1 - chef], task_each,
                                   abs(clip_change[chef]) + abs(clip_change[1 - chef])))
    events = {}
    for event, data in sorted(credits.items()):
        actor, partner, task_each, clip_change = np.mean(data, axis=0).tolist()
        events[event] = {"count": len(data), "actor": round(actor, 5), "partner": round(partner, 5),
                         "task_each": round(task_each, 5)}
        if clip_change:
            events[event]["mean_abs_clip_change"] = round(clip_change, 5)
    return {
        "recorded_policy": behavior,
        "reward_replay": {
            "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
            "clip_abs": CLIP, "clipped_fraction": round(clipped / (2 * len(recorded)), 6),
            "events": events,
            "meaning": ("Mean learner reward difference per event versus the actor waiting, "
                        "holding the partner action fixed. Actor and partner include task_each. "
                        "Clipped fraction counts recorded chef-steps. A pot clearance can permit recovery."),
        },
        "interpretation": ("Behavior belongs only to the recorded policies. Replay measures immediate "
                           "credit on those states and cannot predict the edited policy's return."),
    }


def analyze(rows, source):
    """Return a JSON-compatible report. The rows and reward source are read only."""
    return analyze_prepared(prepare(rows), source)
