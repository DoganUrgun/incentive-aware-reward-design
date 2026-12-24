"""Fixed local reward-ordering audit for recipe-sensitive cooperation.

Panels replay development states in the unmodified simulator, comparing one
agent's INTERACT with STAY while its partner stays. The reference labels describe
immediate recipe-validity events, not optimal long-horizon actions or equilibria.
This is the explicit incentive module, rather than autonomous evidence search.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from .audit import load_transition_bank


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        default=_plain, allow_nan=False).encode()).hexdigest()


def build_recipe_panel(bank: dict, task: str = "forced_coordination", max_per_kind: int = 8) -> dict:
    """Construct a candidate-independent panel from actual development states.

    Enumerates possible immediate interaction outcomes; includes only cases where
    the reward instrumentation observes a recipe-relevant event. Never changes the
    recorded position, recipe, ingredient count, or order to manufacture a case.
    """
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedState
    from .environments import make_environment
    from .rewards import features_from_info

    if (bank.get("provenance", {}).get("split") != "development"
            or bank.get("provenance", {}).get("kind") != "recorded_transitions"):
        raise ValueError("Recipe audit requires recorded development states")
    if max_per_kind < 1:
        raise ValueError("max_per_kind must be positive")
    # Keep time-dependent reward features identical to the development task.
    env = make_environment(task, horizon=int(bank["provenance"].get("horizon", 400)))
    cases, counts, seen = [], {}, set()
    kind_features = {
        "premature_cooking": ("event_premature_cooking_start", -1),
        "invalid_cooking": ("event_invalid_cooking_start", -1),
        "valid_cooking": ("event_valid_cooking_start", 1),
    }
    try:
        env.reset(seed=0)
        for row in bank.get("transitions", []):
            state = row.get("state_before", row.get("reward_state_before"))
            if state is None:
                continue
            for agent in range(2):
                signature = digest({"state": state, "agent": agent})
                if signature in seen:
                    continue
                seen.add(signature)
                branches = {}
                for label, action in (("interact", 5), ("stay", 4)):
                    env.env.state = OvercookedState.from_dict(copy.deepcopy(state))
                    actions = [4, 4]
                    actions[agent] = action
                    _, reward, _, info = env.step(actions)
                    branches[label] = {"actions": actions, "task_reward": float(reward),
                        "features": features_from_info(float(reward), info),
                        "state_after": env.env.state.to_dict()}
                features = branches["interact"]["features"]
                labels = []
                for kind, (feature, preferred) in kind_features.items():
                    if np.asarray(features.get(feature, [0, 0]))[agent] > 0:
                        labels.append((kind, preferred))
                events = features.get("event_pot_soup_pickup", [0, 0])
                if np.asarray(events)[agent] > 0:
                    valid = np.asarray(features.get("held_soup_recipe_valid_after", [0, 0]))[agent] > 0
                    labels.append(("valid_soup_pickup" if valid else "invalid_soup_pickup", 1 if valid else -1))
                for kind, preferred in labels:
                    if counts.get(kind, 0) >= max_per_kind:
                        continue
                    cases.append({"case_id": kind + ":" + str(counts.get(kind, 0)),
                        "kind": kind, "agent": agent, "reference_preference": preferred,
                        "recorded_episode": row.get("episode"), "recorded_step": row.get("step"),
                        "state_before": state, **branches})
                    counts[kind] = counts.get(kind, 0) + 1
            if all(counts.get(kind, 0) >= max_per_kind for kind in
                   (*kind_features, "valid_soup_pickup", "invalid_soup_pickup")):
                break
    finally:
        env.close()
    if not cases:
        raise ValueError("Recorded bank provides no supported recipe audit cases")
    panel = {"schema_version": 1, "task": task, "provenance": {
        "split": "development", "kind": "simulator_counterfactual_panel",
        "source_bank_sha256": digest(bank), "source_bank_provenance": bank["provenance"],
        "construction": "Recorded states; one player's INTERACT versus STAY; partner STAY; native simulator",
        "case_selection": "first cases in recorded order, capped per event kind; independent of reward candidate"},
        "reference": "Prefer exact positive-value recipe cooking/pickup; avoid irreversible premature/invalid recipes.",
        "limitations": "Local recipe preference labels, not optimal-action labels, causal policy improvement, or equilibrium guarantees.",
        "counts": counts, "cases": cases}
    # Ensure a portable finite JSON representation.
    return json.loads(json.dumps(panel, default=_plain, allow_nan=False))


def audit_recipe_preferences(source: str, panel: dict, clip_abs: float = 8.0) -> dict:
    from .rewards import compile_shaping, evaluate_terms
    if (panel.get("schema_version") != 1 or not panel.get("cases")
            or panel.get("provenance", {}).get("split") != "development"):
        raise ValueError("A nonempty fixed development panel is required")
    function = compile_shaping(source)
    rows = []
    for case in panel["cases"]:
        vectors = {}
        for branch in ("interact", "stay"):
            item = case[branch]
            terms = evaluate_terms(function, {k: np.asarray(v, dtype=float)
                for k, v in item["features"].items()}, 2, clip_abs)
            shaping = sum(terms.values(), np.zeros(2))
            vectors[branch] = shaping + float(item["task_reward"]) / 2
        delta = vectors["interact"] - vectors["stay"]
        own_gap = float(delta[case["agent"]])
        preferred_gap = own_gap * case["reference_preference"]
        rows.append({"case_id": case["case_id"], "kind": case["kind"],
            "agent": case["agent"], "interact_minus_stay_own_reward": own_gap,
            "interact_minus_stay_team_reward": float(delta.sum()),
            "reference_preferred_own_reward_gap": preferred_gap,
            "ordering": "aligned" if preferred_gap > 1e-8 else "opposed" if preferred_gap < -1e-8 else "indifferent"})
    groups = {}
    for kind in sorted({row["kind"] for row in rows}):
        subset = [row for row in rows if row["kind"] == kind]
        groups[kind] = {"cases": len(subset), **{label + "_fraction":
            sum(row["ordering"] == label for row in subset) / len(subset)
            for label in ("aligned", "opposed", "indifferent")},
            "mean_reference_preferred_reward_gap": float(np.mean(
                [row["reference_preferred_own_reward_gap"] for row in subset]))}
    return {"source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "panel_sha256": digest(panel), "counts": panel.get("counts", {}),
        "reference": panel.get("reference"), "groups": groups, "cases": rows,
        "limitations": panel.get("limitations")}


def panel_from_path(path: Path, task: str = "forced_coordination", max_per_kind: int = 8):
    return build_recipe_panel(load_transition_bank(path), task, max_per_kind)


def audit_foraging_credit(source: str, bank: dict, clip_abs: float = 1.0) -> dict:
    """Condition reward credit on observed coordination progress and failures.

    These are fixed observational strata, not action counterfactuals. In
    particular, an invalid load can be sensible waiting behavior in context.
    """
    from .rewards import compile_shaping, evaluate_terms
    if (bank.get("provenance", {}).get("split") != "development"
            or not bank.get("transitions")):
        raise ValueError("Nonempty recorded development transitions are required")
    function = compile_shaping(source)
    groups = {key: [] for key in ("successful_joint_load", "unsuccessful_load",
        "own_progress_joint_regression", "joint_target_progress", "explicit_idle")}
    for row in bank["transitions"]:
        features = {k: np.asarray(v, dtype=float) for k, v in row["features"].items()}
        terms = evaluate_terms(function, features, 2, clip_abs)
        reward = sum(terms.values(), np.zeros(2))
        own_progress = features.get("distance_progress", np.zeros(2))
        joint_progress = features.get("joint_target_progress", np.zeros(2))
        collected = features.get("food_collected", np.zeros(2))
        for agent in range(2):
            tags = []
            if features.get("successful_load", np.zeros(2))[agent] > 0:
                tags.append("successful_joint_load")
            if features.get("invalid_load", np.zeros(2))[agent] > 0:
                tags.append("unsuccessful_load")
            if own_progress[agent] > 0 and joint_progress[agent] < 0 and collected[agent] == 0:
                tags.append("own_progress_joint_regression")
            if joint_progress[agent] > 0 and collected[agent] == 0:
                tags.append("joint_target_progress")
            if features.get("idle", np.zeros(2))[agent] > 0:
                tags.append("explicit_idle")
            for tag in tags:
                groups[tag].append({"shaping": float(reward[agent]),
                    "own_progress": float(own_progress[agent]),
                    "joint_progress": float(joint_progress[agent]),
                    "terms": {key: float(value[agent]) for key, value in terms.items()}})
    summary = {}
    for name, rows in groups.items():
        summary[name] = {"agent_transitions": len(rows)}
        if rows:
            summary[name].update({"mean_shaping": float(np.mean([r["shaping"] for r in rows])),
                "positive_shaping_fraction": float(np.mean([r["shaping"] > 1e-8 for r in rows])),
                "mean_terms": {key: float(np.mean([r["terms"][key] for r in rows]))
                    for key in rows[0]["terms"]}})
    return {"source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "bank_sha256": digest(bank), "groups": summary,
        "reference": "Joint distance is the minimum over remaining foods of the maximum agent distance to that same food.",
        "limitations": "Descriptive reward credit on recorded data; no optimal-action, causal-learning or equilibrium claim. "
                       "Target changes and waiting can be useful; interpret with full traces and task learning."}
