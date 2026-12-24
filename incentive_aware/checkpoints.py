"""Evaluate a saved policy checkpoint without retraining or calling an LLM.

The complete original job is checked before a saved actor is loaded. A midpoint
uses the same terminal evaluation seeds and episode count as the final policy.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from .replay_policy import inspect_job, load_terminal_policy
from .rewards import ProgramReward, clip_abs, features_from_info
from .trainer import ROOT, _factory, evaluate_policy

# These are the simulator's attributed event flags, not reward components.
NATIVE_EVENTS = {
    "valid_cooking_starts": "valid_cooking_start",
    "invalid_cooking_starts": "invalid_cooking_start",
    "valid_soup_pickups": "valid_soup_pickup",
    "invalid_soup_pickups": "invalid_soup_pickup",
    "valid_deliveries": "valid_delivery",
    "invalid_deliveries": "invalid_delivery",
}
EVENT_UNIT = "native per-agent event flags summed across both chefs; events per episode"


def file_sha256(path):
    """Hash a large trace in blocks rather than reading it all into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _event_counts(events):
    """A missing flag is an interface error, never an observed zero."""
    if not isinstance(events, dict):
        raise ValueError("Native event dictionary is missing")
    counts = {}
    for name, key in NATIVE_EVENTS.items():
        if key not in events:
            raise ValueError("Missing native event flag: " + key)
        flags = np.asarray(events[key])
        if flags.shape != (2,) or flags.dtype.kind not in "biuf" or not np.isfinite(flags).all():
            raise ValueError("Expected two finite native flags for " + key)
        if not np.isin(flags, [0, 1]).all():
            raise ValueError("Native event flags must be zero or one: " + key)
        counts[name] = int(np.sum(flags > 0))
    return counts


def _event_summary(episodes):
    if not episodes:
        raise ValueError("At least one complete event-count episode is required")
    return {name: {"episode_mean": float(np.mean([row[name] for row in episodes])),
                   "episode_std": float(np.std([row[name] for row in episodes])),
                   "episode_counts": [row[name] for row in episodes],
                   "evaluation_episodes": len(episodes), "unit": EVENT_UNIT}
            for name in NATIVE_EVENTS}


def native_events_from_trace(path, *, expected_episodes, expected_sha256=None):
    """Stream all six native metrics from an existing Overcooked evaluation.

    The first JSONL line contains episode metadata. Following lines are the
    actually recorded transitions; no environment is reconstructed or simulated.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        first = next(stream)
        digest.update(first)
        header = json.loads(first.decode("utf-8-sig"))
        outcomes = header.get("episode_outcomes", [])
        if len(outcomes) != expected_episodes:
            raise ValueError("Trace episode count disagrees with the saved evaluation")
        totals = [{name: 0 for name in NATIVE_EVENTS} for _ in outcomes]
        lengths = [0] * len(outcomes)
        for raw in stream:
            digest.update(raw)
            if not raw.strip():
                continue
            row = json.loads(raw)
            episode = row.get("episode")
            if type(episode) is not int or not 0 <= episode < len(totals):
                raise ValueError("Trace has an unknown episode index")
            if row.get("step") != lengths[episode]:
                raise ValueError("Trace steps must be complete and ordered within each episode")
            lengths[episode] += 1
            for name, count in _event_counts(row.get("events")).items():
                totals[episode][name] += count
    if expected_sha256 is not None and digest.hexdigest() != expected_sha256:
        raise ValueError("Native event trace hash mismatch")
    if lengths != [row["length"] for row in outcomes]:
        raise ValueError("Native event trace is missing recorded transitions")
    return _event_summary(totals)


class _CountNativeEvents:
    """Wrap evaluation only; actions, observations and task rewards pass through."""
    def __init__(self, env, episodes):
        self.env, self.episodes = env, episodes
        self.current = None
        self.steps = 0

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _finish_episode(self):
        if self.current is not None and self.steps:
            self.episodes.append(self.current)
        self.current, self.steps = None, 0

    def reset(self, seed=None):
        self._finish_episode()
        self.current = {name: 0 for name in NATIVE_EVENTS}
        return self.env.reset(seed=seed)

    def step(self, actions):
        result = self.env.step(actions)
        for name, count in _event_counts(result[3].get("event_infos")).items():
            self.current[name] += count
        self.steps += 1
        return result

    def close(self):
        self._finish_episode()
        self.env.close()


def read_assessment(output):
    """Read only a completed, hash-consistent checkpoint assessment."""
    output = Path(output)
    receipt = json.loads((output / "assessment.json").read_text(encoding="utf-8"))
    if receipt.get("status") != "complete" or file_sha256(output / "metrics.json") != receipt["metrics_sha256"]:
        raise ValueError("Incomplete or changed checkpoint assessment")
    request = json.loads((output / "request.json").read_text(encoding="utf-8"))
    if request != receipt["identity"]:
        raise ValueError("Assessment request and completion identities disagree")
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    if (metrics.get("training_update") != receipt["identity"]["training_update"]
            or metrics.get("evaluation_episodes") != receipt["identity"]["evaluation_episodes"]
            or metrics.get("evaluation_seed") != receipt["identity"]["evaluation_seed"]):
        raise ValueError("Assessment checkpoint metadata disagrees")
    return metrics, receipt


def evaluate_checkpoint(job, update, output, *, periodic=False):
    """Return final-quality evaluation metrics for a completed job checkpoint.

    An identical complete assessment is reused. If an assessment was interrupted,
    the same fixed evaluation is repeated; the original training job stays intact.
    """
    job, output = Path(job).resolve(strict=True), Path(output).resolve()
    run_root = (ROOT / "runs").resolve()
    if not job.is_relative_to(run_root) or not output.is_relative_to(run_root) or output == run_root:
        raise ValueError("Jobs and assessments must be inside this repository's runs/ folder")
    if output == job or job.is_relative_to(output):
        raise ValueError("An assessment cannot replace its training job")
    if output.is_relative_to(job) and not output.is_relative_to(job / "assessments"):
        raise ValueError("Place within-job assessments under assessments/")
    verified = inspect_job(job)
    config = verified["config"]
    if type(update) is not int or not 1 <= update <= config.iterations:
        raise ValueError("Choose an existing positive checkpoint update")
    if update != config.iterations:
        inputs = verified["inputs"]
        attempt = verified["summary"]["attempt_directory"].replace("\\", "/")
        checkpoint_dir = attempt + f"/checkpoints/update_{update:06d}"
        metadata = inputs.json(checkpoint_dir + "/metadata.json")
        expected_directory = (job / checkpoint_dir).relative_to(ROOT).as_posix()
        if (metadata.get("job_identity") != verified["summary"]["job_identity"]
                or metadata.get("update") != update
                or metadata.get("directory", "").replace("\\", "/") != expected_directory):
            raise ValueError("Saved checkpoint identity or directory disagrees")
        verified["actor_bytes"] = inputs.data(checkpoint_dir + "/actor.pt", metadata["actor_sha256"])
        verified["critic_bytes"] = inputs.data(checkpoint_dir + "/critic.pt", metadata["critic_sha256"])
        verified["checkpoint"] = metadata
    checkpoint = verified["checkpoint"]
    # Recover the five-episode progress sample at B separately from its 30-episode endpoint.
    if periodic:
        config = replace(config, final_eval_episodes=config.eval_episodes,
                         eval_seed=config.eval_seed + update * 1000 - 1234567)
    identity = {"job_identity": verified["summary"]["job_identity"],
                "reward_source_sha256": verified["source_sha256"],
                "training_update": update, "actor_sha256": checkpoint["actor_sha256"],
                "critic_sha256": checkpoint["critic_sha256"],
                "evaluation_episodes": config.final_eval_episodes,
                "evaluation_seed": config.eval_seed + 1234567,
                "helper_sha256": file_sha256(__file__)}
    if (output / "request.json").exists():
        previous = json.loads((output / "request.json").read_text(encoding="utf-8"))
        if previous != identity:
            raise ValueError("Checkpoint assessment settings changed; choose another output directory")
        if (output / "assessment.json").exists():
            metrics, receipt = read_assessment(output)
            if receipt["identity"] != identity:
                raise ValueError("Checkpoint assessment identity changed")
            return metrics
    elif output.exists():
        raise FileExistsError("Existing assessment folder has no matching request")
    else:
        output.mkdir(parents=True)
        _write_json(output / "request.json", identity)
    torch.set_num_threads(config.torch_threads)
    policy = load_terminal_policy(verified)
    reward = ProgramReward(verified["source"], clip_abs=config.shaping_clip or clip_abs(config.task), n_agents=2)
    factory = _factory(config, record_states=False)
    event_episodes = []
    native_events = not config.task.startswith("lbf")
    evaluation_factory = (lambda: _CountNativeEvents(factory(), event_episodes)) if native_events else factory
    metrics = evaluate_policy(policy, reward, evaluation_factory, replace(config, record_snapshots=False), output,
        episodes=config.final_eval_episodes, seed=config.eval_seed + 1234567, update=update,
        checkpoint=checkpoint, source_sha256=verified["source_sha256"], feature_fn=features_from_info)
    if native_events:
        if len(event_episodes) != config.final_eval_episodes:
            raise ValueError("Native event counting missed an evaluation episode")
        metrics["native_events"] = _event_summary(event_episodes)
    _write_json(output / "metrics.json", metrics)
    _write_json(output / "assessment.json", {"status": "complete", "identity": identity,
        "metrics_sha256": file_sha256(output / "metrics.json"), "training_performed": False,
        "api_called": False, "independent_policy_replicate": False})
    return metrics
