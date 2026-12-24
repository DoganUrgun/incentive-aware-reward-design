"""Evaluate a verified terminal policy on CPU; never train or call a model.

The compact job needs summary/config/registration/source hashes/reward, runtime,
and terminal actor/critic/metadata only. Omitted intermediate checkpoints,
optimizers and recorded traces are not consumed. Outputs are new replay
assessments, not independent trained-policy replicates. No credentials are read.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path, PurePosixPath

import torch

from .individual_mappo import IndividualMAPPOPolicy
from .trainer import ROOT, TrainConfig


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()


def _relative(value):
    text = str(value).replace("\\", "/")
    path = PurePosixPath(text)
    if (path.is_absolute() or ":" in text or any(part in {"", ".", ".."} for part in text.split("/"))):
        raise ValueError("Expected an unambiguous relative artifact path")
    return path.as_posix()


class JobInputs:
    """Read only explicit consumed files and require their registered hashes."""

    def __init__(self, job):
        self.job = Path(job).resolve(strict=True)
        self.consumed = {}
        self.declared = None

    def data(self, relative, expected=None):
        name = _relative(relative)
        path = (self.job / name).resolve()
        if not path.is_relative_to(self.job):
            raise ValueError("Job artifact escaped its directory")
        data = path.read_bytes()
        observed = _sha(data)
        if self.declared is not None:
            declared = self.declared.get(name)
            if declared is None or observed != declared:
                raise ValueError("Registered artifact hash mismatch: " + name)
        if expected is not None and observed != expected:
            raise ValueError("Checkpoint artifact hash mismatch: " + name)
        record = {"path": name, "sha256": observed, "bytes": len(data)}
        if name in self.consumed and self.consumed[name] != record:
            raise ValueError("Job input changed during replay: " + name)
        self.consumed[name] = record
        return data

    def json(self, relative, expected=None):
        return json.loads(self.data(relative, expected).decode("utf-8-sig"))


def inspect_job(job, *, implementation_root=ROOT):
    """Validate portable terminal artifacts without reading omitted data."""
    inputs = JobInputs(job)
    summary = inputs.json("summary.json")
    if summary.get("status") != "complete":
        raise ValueError("Only a completed policy job can be replayed")
    declared = summary.get("artifact_sha256", {})
    inputs.declared = {_relative(name): value for name, value in declared.items()}
    if len(inputs.declared) != len(declared):
        raise ValueError("Duplicate normalized artifact hash entry")
    registration = inputs.json("registration.json")
    config_dict = inputs.json("config.json")
    config = TrainConfig(**config_dict)
    if config_dict != summary.get("config") or config_dict != registration.get("config"):
        raise ValueError("Summary, registration and configuration disagree")
    if config.learner_mode != "individual":
        raise ValueError("This replay helper supports the registered individual-return learner")
    if registration.get("overrides", {"environment": None, "reward": None}) != {"environment": None, "reward": None}:
        raise ValueError("Environment/reward override jobs require their own replay implementation")
    identity = _sha(_json_bytes(registration))
    if identity != summary.get("job_identity"):
        raise ValueError("Registered job identity mismatch")
    source_hashes = inputs.json("source_sha256.json")
    if source_hashes != registration.get("implementation_sha256"):
        raise ValueError("Registered implementation source mapping changed")
    implementation_root = Path(implementation_root).resolve(strict=True)
    verified_sources = []
    for name, expected in source_hashes.items():
        relative = _relative(name)
        path = (implementation_root / relative).resolve()
        if not path.is_relative_to(implementation_root) or path.suffix != ".py":
            raise ValueError("Implementation source escaped the code root")
        observed = _sha(path.read_bytes())
        if observed != expected:
            raise ValueError("Replay implementation source hash mismatch: " + relative)
        verified_sources.append({"path": relative, "sha256": observed})
    raw_reward = inputs.data("reward.py")
    # Training wrote source + one extra newline in text mode. Verify file bytes
    # independently, then recover the exact pre-write source string.
    text = io.TextIOWrapper(io.BytesIO(raw_reward), encoding="utf-8-sig").read()
    reward_hash = registration["reward_source_sha256"]
    if summary.get("source_sha256") != reward_hash:
        raise ValueError("Summary and registered reward source hashes disagree")
    sources = [text] + ([text[:-1]] if text.endswith("\n") else [])
    source = next((value for value in sources if _sha(value.encode()) == reward_hash), None)
    if source is None:
        raise ValueError("Reward file does not recover the exact registered source")
    attempt = _relative(summary["attempt_directory"])
    runtime = inputs.json(attempt + "/runtime.json")
    if runtime != summary.get("runtime") or runtime.get("learner_mode") != "individual":
        raise ValueError("Saved and embedded runtime disagree")
    hidden = [config.hidden_size] * config.hidden_layers
    if runtime.get("hidden_sizes") != hidden or runtime.get("n_agents") != 2:
        raise ValueError("Runtime dimensions disagree with the registered architecture")
    checkpoint = summary["checkpoint"]
    if checkpoint.get("update") != config.iterations or checkpoint.get("job_identity") != identity:
        raise ValueError("Replay requires the terminal checkpoint for this job")
    checkpoint_dir = attempt + f"/checkpoints/update_{config.iterations:06d}"
    recorded_directory = _relative(checkpoint["directory"])
    if not recorded_directory.endswith("/" + checkpoint_dir):
        raise ValueError("Terminal checkpoint directory disagrees with the registered attempt")
    metadata = inputs.json(checkpoint_dir + "/metadata.json")
    if metadata != checkpoint:
        raise ValueError("Saved and embedded checkpoint metadata disagree")
    actor = inputs.data(checkpoint_dir + "/actor.pt", checkpoint["actor_sha256"])
    critic = inputs.data(checkpoint_dir + "/critic.pt", checkpoint["critic_sha256"])
    original = summary["final_eval"]
    if (original.get("evaluation_seed") != config.eval_seed + 1234567
            or original.get("training_update") != config.iterations
            or original.get("evaluation_episodes") != config.final_eval_episodes):
        raise ValueError("Original terminal evaluation metadata disagrees with the configuration")
    return {"inputs": inputs, "summary": summary, "config": config, "runtime": runtime,
            "source": source, "source_sha256": reward_hash, "checkpoint": checkpoint,
            "actor_bytes": actor, "critic_bytes": critic, "verified_sources": verified_sources}


def load_terminal_policy(verified):
    runtime = verified["runtime"]
    policy = IndividualMAPPOPolicy(runtime["obs_dim"], runtime["act_dim"], runtime["n_agents"],
                                   tuple(runtime["hidden_sizes"]), device=torch.device("cpu"))
    policy.actor.load_state_dict(torch.load(io.BytesIO(verified["actor_bytes"]), map_location="cpu", weights_only=True), strict=True)
    policy.critic.load_state_dict(torch.load(io.BytesIO(verified["critic_bytes"]), map_location="cpu", weights_only=True), strict=True)
    policy.eval()
    return policy
