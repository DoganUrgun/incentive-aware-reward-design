"""Identical bounded reward language for all reward-search conditions.

Reward programs use a straight-line NumPy compiler. Rich instrumentation is exposed
as finite per-agent numeric vectors; scalar state quantities are broadcast and
coordinate matrices are split into explicitly named coordinate vectors. The
task reward is added exactly once, outside the candidate's shaping program.
"""
from __future__ import annotations

import copy
import ast
import hashlib
import numpy as np

from . import reward_contract as _core
from incentive_aware.environments import FEATURE_SCHEMA_VERSION
from overcooked.rewards import parse_overcooked_reward_components

compile_shaping = _core.compile_shaping
SPARSE_SOURCE = _core.SPARSE_SOURCE
OVERCOOKED_MANUAL_SOURCE = _core.OVERCOOKED_MANUAL_SOURCE
MAX_FEATURES = 1024
RESERVED_TERM = _core.RESERVED_TERM

LBF_MANUAL_SOURCE = '''def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    before = features.get("potential_before", z)
    after = features.get("potential_after", z)
    after = np.where(features.get("success", z) > 0, z, after)
    return {"distance_potential": 0.99 * after - before}
'''


def clip_abs(task_name):
    return 1.0 if str(task_name).startswith("lbf") else 8.0


def manual_source(task_name):
    return LBF_MANUAL_SOURCE if str(task_name).startswith("lbf") else OVERCOOKED_MANUAL_SOURCE


def _vector(value, n_agents, name):
    raw = np.asarray(value)
    if raw.dtype.kind not in "biuf" or raw.ndim > 1:
        raise ValueError(f"Feature {name} must be a numeric scalar or per-agent vector")
    array = raw.astype(np.float64).reshape(-1)
    if array.size == 1:
        array = np.full(n_agents, float(array[0]), dtype=np.float64)
    if array.size != n_agents or not np.isfinite(array).all():
        raise ValueError(f"Feature {name} must have {n_agents} finite values")
    return array.copy()


def features_from_info(task_reward: float, info: dict, n_agents: int = 2):
    if not isinstance(info, dict) or not np.isfinite(task_reward):
        raise ValueError("Finite task reward and dictionary instrumentation required")
    _, native = parse_overcooked_reward_components(task_reward, info, n_agents)
    features = {"task_reward": np.full(n_agents, float(task_reward)), "native_shaping": _vector(native, n_agents, "native_shaping")}
    for key, value in info.get("event_infos", {}).items():
        features["event_" + key] = _vector(value, n_agents, "event_" + key)
    for key, value in info.get("reward_features", {}).items():
        if isinstance(value, str):
            continue  # Descriptive task_name belongs to metadata, not reward code.
        raw = np.asarray(value)
        if raw.dtype.kind not in "biuf":
            continue  # Text held-object labels remain in raw evidence.
        if raw.ndim == 2 and raw.shape[0] == n_agents and raw.dtype.kind in "biuf":
            for j in range(raw.shape[1]):
                features[f"{key}_coordinate_{j}"] = _vector(raw[:, j], n_agents, key)
        else:
            if key in {"task_reward", "native_shaping"} or key.startswith("event_"):
                raise ValueError(f"Instrumentation cannot shadow reserved feature {key}")
            features[key] = _vector(value, n_agents, key)
    if len(features) > MAX_FEATURES:
        raise ValueError("Instrumentation exceeds the declared feature-count limit")
    return features


def evaluate_terms(fn, features, n_agents, clip_abs, remove_term=None, expected_names=None):
    bound = _core._checked_clip(clip_abs)
    if not isinstance(n_agents, int) or not 1 <= n_agents <= _core.MAX_ARRAY_ELEMENTS:
        raise ValueError("Invalid agent count")
    if not isinstance(features, dict) or len(features) > MAX_FEATURES:
        raise ValueError("Instrumentation exceeds the declared feature-count limit")
    for name, value in features.items():
        if not isinstance(name, str):
            raise ValueError("Feature names must be strings")
        array = _core._small_array(value)
        if array.shape != (n_agents,) or not np.isfinite(array).all():
            raise ValueError("Each feature must be a finite per-agent vector")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        result = fn(features, n_agents)
    if not isinstance(result, dict) or not 1 <= len(result) <= 12:
        raise ValueError("Return 1..12 named shaping components")
    terms = {}
    for name, value in result.items():
        if not isinstance(name, str) or not name.isidentifier() or len(name) > 64 or name == RESERVED_TERM:
            raise ValueError("Invalid or reserved shaping component name")
        terms[name] = _vector(value, n_agents, name)
        if np.any(np.abs(terms[name]) > _core.MAX_TERM_ABS):
            raise ValueError("Shaping component exceeds its magnitude bound")
    if expected_names is not None and set(terms) != set(expected_names):
        raise ValueError("Named shaping components must remain fixed across instrumentation")
    if remove_term is not None:
        if remove_term not in terms:
            raise ValueError("Unknown shaping component to remove")
        del terms[remove_term]
    total = sum(terms.values(), np.zeros(n_agents))
    clipped = np.clip(total, -bound, bound)
    terms[RESERVED_TERM] = clipped - total
    actual = sum(terms.values(), np.zeros(n_agents))
    if np.any(np.abs(actual) > bound):
        terms[RESERVED_TERM] = np.nextafter(clipped, np.zeros_like(clipped)) - total
    if not all(np.isfinite(value).all() for value in terms.values()):
        raise ValueError("Nonfinite clipped reward")
    return terms


def validate_source(source, clip_abs=8.0, fixture=None, n_agents=2):
    fn = compile_shaping(source)
    cases = [{}, {"native_shaping": np.asarray([3.0, 0.0]), "task_reward": np.zeros(2),
                   "event_potting_onion": np.asarray([1.0, 0.0])}]
    if fixture is not None:
        cases.append({k: _vector(v, n_agents, k) for k, v in fixture.items()})
    names = None
    for features in cases:
        inputs = [copy.deepcopy(features), copy.deepcopy(features)]
        a, b = [evaluate_terms(fn, value, n_agents, clip_abs, expected_names=names) for value in inputs]
        if set(a) != set(b) or any(not np.array_equal(a[k], b[k]) for k in a):
            raise ValueError("Reward program is not deterministic")
        if any(set(value) != set(features) or any(not np.array_equal(value[k], features[k]) for k in features) for value in inputs):
            raise ValueError("Input mutation detected")
        names = [name for name in a if name != RESERVED_TERM]
    return {"valid": True, "cases": len(cases), "clip_abs": float(clip_abs), "term_names": names,
            "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "max_features": MAX_FEATURES, "feature_schema_version": FEATURE_SCHEMA_VERSION}


class ProgramReward:
    def __init__(self, source, clip_abs=8.0, remove_term=None, n_agents=2):
        if n_agents != 2:
            raise ValueError("The environment contract uses two agents")
        validation = validate_source(source, clip_abs, n_agents=n_agents)
        self.fn, self.term_names = compile_shaping(source), tuple(validation["term_names"])
        self.clip_abs, self.remove_term, self.n_agents = _core._checked_clip(clip_abs), remove_term, n_agents
        tree = ast.parse(source)
        referenced = set()
        needs_all = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "len" and any(isinstance(arg, ast.Name) and arg.id == "features" for arg in node.args):
                needs_all = True
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == "features" and node.func.attr == "get":
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    referenced.add(node.args[0].value)
                else:
                    needs_all = True
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "features":
                if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                    referenced.add(node.slice.value)
                else:
                    needs_all = True
        self.required_feature_names = None if needs_all else frozenset(referenced)
        if remove_term is not None and remove_term not in self.term_names:
            raise ValueError("Unknown shaping component to remove")

    def __call__(self, task_reward, info):
        features = features_from_info(task_reward, info, self.n_agents)
        terms = evaluate_terms(self.fn, features, self.n_agents, self.clip_abs, self.remove_term, self.term_names)
        shaping = sum(terms.values(), np.zeros(self.n_agents))
        if not np.isfinite(shaping).all() or np.any(np.abs(shaping) > self.clip_abs):
            raise ValueError("Shaping escaped the finite clipping envelope")
        task = np.full(self.n_agents, float(task_reward) / self.n_agents)
        reward = task + shaping
        return reward, {"team_sparse": float(task_reward), "team_shaped": float(shaping.sum()),
            "team_train_reward": float(reward.sum()), "task_by_agent": task,
            "shaping_by_agent": shaping, "reward_components": terms,
            "feature_schema_version": FEATURE_SCHEMA_VERSION, "feature_count": len(features)}
