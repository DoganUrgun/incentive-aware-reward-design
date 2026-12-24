"""Observed-transition reward audits; no training or claims of policy improvement.

Only an explicitly labelled bank of recorded development transitions is accepted.
Synthetic contract fixtures are useful elsewhere, but are not an evidence bank.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from incentive_aware.rewards import compile_shaping, evaluate_terms, validate_source


CAVEAT = ("This is an audit of the supplied finite development transition bank, not a proof "
          "of global reward equivalence, incentive compatibility, policy invariance, or improved "
          "task learning. Provenance is caller-declared, not independently verified. Newly "
          "reachable states and rare events may be absent. The unchanged task reward cancels "
          "in the parent/candidate comparison; reported signals are shaping rewards.")


def _canonical_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _source_hash(source: str) -> str:
    if not isinstance(source, str):
        raise ValueError("Reward source must be a string")
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _validated_bank(bank: dict) -> tuple[list[dict], dict, str]:
    if not isinstance(bank, dict) or bank.get("schema_version") != 1:
        raise ValueError("A schema_version=1 recorded transition bank is required")
    if bank.get("n_agents", 2) != 2:
        raise ValueError("The current reward/learner contract supports exactly two agents")
    provenance = bank.get("provenance")
    if (not isinstance(provenance, dict) or provenance.get("kind") != "recorded_transitions"
            or provenance.get("split") != "development"):
        raise ValueError("Bank must declare recorded_transitions provenance and development split")
    transitions = bank.get("transitions")
    if not isinstance(transitions, list) or not transitions:
        raise ValueError("Transition bank must contain at least one recorded transition")
    try:
        bank_sha256 = hashlib.sha256(_canonical_bytes(bank)).hexdigest()
    except (TypeError, ValueError) as exc:
        raise ValueError("Bank must be finite JSON data") from exc
    features_list = []
    for index, transition in enumerate(transitions):
        if not isinstance(transition, dict) or not isinstance(transition.get("features"), dict):
            raise ValueError(f"Transition {index} must contain a features dictionary")
        features = {}
        for name, value in transition["features"].items():
            try:
                array = np.asarray(value)
                if (not isinstance(name, str) or array.dtype.kind not in "biuf"
                        or array.shape != (2,) or not np.isfinite(array).all()):
                    raise ValueError("Each feature must be a finite numeric length-two vector")
                features[name] = array.astype(np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid feature in transition {index}") from exc
        features_list.append(features)
    return features_list, provenance, bank_sha256


def _signals(source: str, features_list: list[dict], clip_abs: float):
    function = compile_shaping(source)
    names = None
    rows = []
    components = {}
    for features in features_list:
        terms = evaluate_terms(function, features, 2, clip_abs)
        if names is None:
            names = set(terms)
            components = {name: [] for name in terms}
        if set(terms) != names:
            raise ValueError("Reward term names must remain fixed across recorded transitions")
        for name, values in terms.items():
            components[name].append(values)
        signal = sum(terms.values(), np.zeros(2, dtype=np.float64))
        if not np.isfinite(signal).all():
            raise ValueError("Non-finite evaluated reward signal")
        rows.append(signal)
    return np.asarray(rows), {name: np.asarray(values) for name, values in components.items()}


def _term_statistics(components: dict, atol: float) -> dict:
    return {name: {
        "active_transition_fraction": float(np.mean(np.any(np.abs(values) > atol, axis=1))),
        "active_agent_signal_fraction": float(np.mean(np.abs(values) > atol)),
        "mean_abs_agent_magnitude": float(np.mean(np.abs(values))),
        "max_abs_agent_magnitude": float(np.max(np.abs(values))),
        "mean_team_contribution": float(np.mean(values.sum(axis=1))),
        "mean_abs_team_contribution": float(np.mean(np.abs(values.sum(axis=1)))),
    } for name, values in sorted(components.items())}


def _signal_hash(values: np.ndarray) -> str:
    # Normalize signed zeros; preserve every other evaluated float exactly.
    normalized = np.asarray(values, dtype="<f8").copy()
    normalized[normalized == 0] = 0
    return hashlib.sha256(normalized.tobytes(order="C")).hexdigest()


def audit_candidate(parent_source: str, candidate_source: str, bank: dict,
                    clip_abs: float = 8.0, learner_mode: str = "team",
                    atol: float = 1e-8) -> dict:
    """Compare exact source programs on actual, caller-declared recorded data.

    `team` matches the existing MAPPO sum-and-repeat learner. `individual` reports
    the alternative interpretation only; this function does not install such a
    learner or claim that it exists in the current project.
    """
    if learner_mode not in {"team", "individual"}:
        raise ValueError("learner_mode must be team or individual")
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative")
    parent_hash, candidate_hash = _source_hash(parent_source), _source_hash(candidate_source)
    features, provenance, bank_hash = _validated_bank(bank)
    # Match the actual training wrapper's contract, including missing-key and
    # fixed-component checks, rather than accepting a replay-only program.
    validate_source(parent_source, clip_abs, fixture=features[0])
    validate_source(candidate_source, clip_abs, fixture=features[0])
    parent, parent_terms = _signals(parent_source, features, clip_abs)
    candidate, candidate_terms = _signals(candidate_source, features, clip_abs)
    delta = candidate - parent
    team_delta = candidate.sum(axis=1) - parent.sum(axis=1)
    changed_agents = np.any(np.abs(delta) > atol, axis=1)
    changed_team = np.abs(team_delta) > atol
    any_agent, any_team = bool(changed_agents.any()), bool(changed_team.any())
    # Per-agent tolerance accumulation can make team changes visible even when
    # neither individual difference exceeds atol. Always report both directly.
    classification = ("team_reward_change" if any_team else
                      "team_equivalent_redistribution" if any_agent else "no_observed_change")
    effective = any_team if learner_mode == "team" else any_agent
    return {
        "schema_version": 1, "valid": True,
        "parent_source_sha256": parent_hash, "candidate_source_sha256": candidate_hash,
        "bank_sha256": bank_hash, "n_transitions": len(features), "n_agents": 2,
        "bank_provenance": provenance, "clip_abs": float(clip_abs), "atol": float(atol),
        "learner_mode": learner_mode, "classification": classification,
        "effective_for_learner": effective, "no_observed_change": not (any_agent or any_team),
        "reward_equivalent_on_bank": not any_agent,
        "team_equivalent_on_bank": not any_team,
        "team_equivalent_redistribution": any_agent and not any_team,
        "agent_changed_transition_fraction": float(changed_agents.mean()),
        "agent_changed_signal_fraction": float(np.mean(np.abs(delta) > atol)),
        "team_changed_transition_fraction": float(changed_team.mean()),
        "max_abs_agent_change": float(np.max(np.abs(delta))),
        "max_abs_team_change": float(np.max(np.abs(team_delta))),
        "agent_signal_sha256": _signal_hash(candidate),
        "team_signal_sha256": _signal_hash(candidate.sum(axis=1)),
        "parent_agent_signal_sha256": _signal_hash(parent),
        "parent_team_signal_sha256": _signal_hash(parent.sum(axis=1)),
        "candidate_terms": _term_statistics(candidate_terms, atol),
        "parent_terms": _term_statistics(parent_terms, atol), "caveat": CAVEAT,
    }


def load_transition_bank(path: str | Path) -> dict:
    """Load JSON, or JSONL with one metadata header and transition rows.

    JSONL first line is the bank object without `transitions`; remaining lines
    contain the individual {"features": ...} recorded transitions.
    """
    path = Path(path)
    if any(part.lower() in {"final", "heldout", "held_out", "held-out", "final_seeds"}
           for part in path.parts):
        raise ValueError("Final/held-out transition banks are forbidden")
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        if not rows or not isinstance(rows[0], dict) or "transitions" in rows[0]:
            raise ValueError("JSONL bank needs a metadata header without transitions")
        bank = {**rows[0], "transitions": rows[1:]}
    else:
        bank = json.loads(text)
    _validated_bank(bank)
    return bank


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--clip-abs", type=float, default=8.0)
    parser.add_argument("--learner-mode", choices=["team", "individual"], default="team")
    args = parser.parse_args(argv)
    report = audit_candidate(args.parent.read_text(encoding="utf-8-sig"),
                             args.candidate.read_text(encoding="utf-8-sig"),
                             load_transition_bank(args.bank), args.clip_abs, args.learner_mode)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
