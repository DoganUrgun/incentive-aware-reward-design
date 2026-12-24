"""Isolated policy training jobs with individual credit, measured evaluations and traces.

No API calls occur here. Completed jobs are reused only for identical identities.
Interrupted jobs restart from the same configured seed in a NEW attempt directory;
their logs/checkpoints remain intact. This is not exact mid-rollout resumption.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import shutil
import time
from uuid import uuid4

import numpy as np
import torch

from mappo import MAPPOPolicy, PPOConfig, PPOUpdater, collect_rollout_vec, get_device, set_seed
from mappo.envs import make_vec_env
from .evaluation import evaluate_overcooked
from .individual_mappo import IndividualMAPPOPolicy, IndividualPPOUpdater, collect_individual_rollout

ROOT = Path(__file__).resolve().parents[1]
LEARNER_VERSION = "incentive_aware_individual_or_team_v1"


@dataclass(frozen=True)
class TrainConfig:
    task: str = "forced_coordination"
    horizon: int = 200
    seed: int = 0
    split: str = "development"
    learner_mode: str = "individual"
    iterations: int = 200
    n_envs: int = 8
    rollout_len: int = 256
    vec_mode: str = "subproc"
    prefer_cuda: bool = True
    torch_deterministic: bool = False
    torch_threads: int = 1
    hidden_size: int = 128
    hidden_layers: int = 2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    lr_actor: float = 0.0003
    lr_critic: float = 0.0003
    update_epochs: int = 4
    minibatch_size: int = 256
    clip_eps: float = 0.2
    vf_clip_eps: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = 0.02
    normalize_adv: bool = True
    shaping_clip: float = 0.0  # zero selects the task family's documented bound
    eval_every: int = 20
    eval_episodes: int = 5
    final_eval_episodes: int = 30
    eval_seed: int = 20261116
    eval_deterministic: bool = False
    record_snapshots: bool = True
    save_every: int = 0
    lbf_grid_size: int = 0
    lbf_food_count: int = 0
    lbf_sight: int = 0
    lbf_player_level: int = 0
    lbf_food_level: int = 0

    def __post_init__(self):
        positive = ("horizon", "iterations", "n_envs", "rollout_len", "torch_threads", "hidden_size",
                    "hidden_layers", "update_epochs", "minibatch_size", "eval_episodes", "final_eval_episodes")
        if any(type(getattr(self, key)) is not int or getattr(self, key) < 1 for key in positive):
            raise ValueError("Training dimensions and episode counts must be positive integers")
        if self.learner_mode not in {"individual", "team"} or self.vec_mode not in {"dummy", "subproc"}:
            raise ValueError("Unknown learner or vector-environment mode")
        if self.split not in {"development", "calibration", "final"}:
            raise ValueError("Use an explicit development, calibration or final split")
        if self.eval_every < 0 or self.save_every < 0 or self.shaping_clip < 0:
            raise ValueError("Intervals and shaping bound cannot be negative")
        if not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("Discounts must be in [0,1]")
        if any(not np.isfinite(value) for value in asdict(self).values() if isinstance(value, float)):
            raise ValueError("Configuration must be finite")


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError("Unsupported artifact value: " + type(value).__name__)


def _bytes(value):
    return (json.dumps(_plain(value), sort_keys=True, allow_nan=False, ensure_ascii=False, indent=2) + "\n").encode()


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path, value, *, replace=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _bytes(value)
    if not replace:
        with path.open("xb") as handle:
            handle.write(payload)
        return
    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    try:
        temporary.write_bytes(payload)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@contextmanager
def _job_lock(output):
    """OS locks release on process exit, so interrupted jobs leave no stale lock."""
    handle = (output / "run.lock").open("a+b")
    try:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("This output directory already has an active training job") from exc
        yield
    finally:
        # Closing also releases a lock if an exception occurred before unlock.
        handle.close()


@contextmanager
def _evaluation_rng(seed):
    numpy_state, python_state = np.random.get_state(), random.getstate()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        try:
            np.random.seed(seed % (2 ** 32))
            random.seed(seed)
            torch.manual_seed(seed)
            yield
        finally:
            np.random.set_state(numpy_state)
            random.setstate(python_state)


def _factory(config, *, record_states=True, feature_names=None):
    from .environments import EnvFactory
    names = {"grid_size": "lbf_grid_size", "max_food": "lbf_food_count", "sight": "lbf_sight",
             "player_level": "lbf_player_level", "food_level": "lbf_food_level"}
    options = {name: getattr(config, field) for name, field in names.items() if getattr(config, field)}
    options["record_states"] = bool(record_states)
    if feature_names is not None:
        options["feature_names"] = tuple(sorted(feature_names))
    return EnvFactory(config.task, horizon=config.horizon, options=options or None)


def _implementation_sources():
    names = ("incentive_aware/trainer.py", "incentive_aware/individual_mappo.py",
             "incentive_aware/environments.py", "incentive_aware/rewards.py",
             "incentive_aware/base_environments.py", "incentive_aware/reward_contract.py",
             "mappo/mappo.py", "mappo/envs.py", "incentive_aware/evaluation.py", "overcooked/envs.py", "overcooked/rewards.py")
    return {name: _hash(ROOT / name) for name in names if (ROOT / name).is_file()}


class _RewardMeter:
    """Validate and report the same vector actually consumed by the learner."""
    def __init__(self, reward_fn, agents, recorder=None):
        self.reward_fn, self.agents, self.recorder = reward_fn, agents, recorder
        self.reset()

    def reset(self):
        self.task_total = 0.0
        self.shaping_total = np.zeros(self.agents, dtype=np.float64)
        self.components = {}

    def __call__(self, task, info):
        reward, detail = self.reward_fn(task, info)
        detail = dict(detail)
        reward = np.asarray(reward, dtype=np.float64)
        if reward.shape != (self.agents,) or not np.isfinite(reward).all():
            raise ValueError("Training reward must be a finite per-agent vector")
        task_n = np.asarray(detail.get("task_by_agent", np.full(self.agents, task / self.agents)), dtype=np.float64)
        shaping = np.asarray(detail.get("shaping_by_agent", reward - task_n), dtype=np.float64)
        if (task_n.shape != reward.shape or shaping.shape != reward.shape
                or not np.isfinite(task_n).all() or not np.isfinite(shaping).all()
                or not np.isclose(task_n.sum(), task, rtol=1e-6, atol=1e-6)
                or not np.allclose(reward, task_n + shaping, rtol=1e-6, atol=1e-6)):
            raise ValueError("Reward decomposition must preserve the task term once")
        components = detail.get("reward_components", {"shaping": shaping})
        if not isinstance(components, dict) or not components:
            raise ValueError("Named additive reward components are required")
        components = {str(name): np.asarray(value, dtype=np.float64) for name, value in components.items()}
        if any(value.shape != reward.shape or not np.isfinite(value).all() for value in components.values()):
            raise ValueError("Every logged component must be a finite per-agent vector")
        if not np.allclose(sum(components.values(), np.zeros(self.agents)), shaping, rtol=1e-6, atol=1e-6):
            raise ValueError("Named components must sum to the actual shaping")
        detail.update(task_by_agent=task_n, shaping_by_agent=shaping, reward_components=components,
                      team_sparse=float(task), team_shaped=float(shaping.sum()), team_train_reward=float(reward.sum()))
        self.task_total += task
        self.shaping_total += shaping
        for name, value in components.items():
            self.components.setdefault(name, np.zeros(self.agents, dtype=np.float64))[:] += value
        if self.recorder is not None:
            self.recorder.reward(task, info, reward, detail)
        return reward, detail


class _TraceRecorder:
    def __init__(self, agents, feature_fn, gamma, output, provenance):
        self.agents, self.feature_fn, self.gamma = agents, feature_fn, gamma
        self.output, self.provenance = output, provenance
        self.episodes, self.current, self.pending = [], None, None
        self.steps = 0
        self.body = None
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            self.body = output.with_name("transitions.partial.jsonl").open("x", encoding="utf-8")

    def begin(self, seed):
        self.end_episode()
        self.current = {"episode": len(self.episodes), "seed": seed, "length": 0, "task_return": 0.0,
                        "agent_train_return": np.zeros(self.agents), "discounted_agent_shaping_return": np.zeros(self.agents),
                        "components": {}, "done": False}

    def reward(self, task, info, reward, detail):
        row, self.pending = self.pending, None
        if row is None or self.current is None:
            raise RuntimeError("Transition recorder did not observe the environment step")
        episode, step = self.current, self.current["length"]
        episode["task_return"] += task
        episode["agent_train_return"] += reward
        episode["discounted_agent_shaping_return"] += self.gamma ** step * detail["shaping_by_agent"]
        for name, value in detail["reward_components"].items():
            episode["components"].setdefault(name, np.zeros(self.agents))[:] += value
        episode["length"] += 1
        episode["done"] = row["done"]
        row.update(episode=episode["episode"], step=step, episode_seed=episode["seed"],
                   task_reward=task, reward_by_agent=reward, task_by_agent=detail["task_by_agent"],
                   shaping_by_agent=detail["shaping_by_agent"], reward_components=detail["reward_components"],
                   features=self.feature_fn(task, info, self.agents))
        if self.body is not None:
            self.body.write(json.dumps(_plain(row), allow_nan=False, separators=(",", ":")) + "\n")
        self.steps += 1

    def end_episode(self):
        if self.current is not None and self.current["length"]:
            self.episodes.append(self.current)
        self.current = None

    def finish(self):
        self.end_episode()
        if self.pending is not None:
            raise RuntimeError("An observed transition lacks its executed reward record")
        if self.body is not None:
            self.body.close()
            header = {"schema_version": 1, "n_agents": self.agents, "provenance": self.provenance,
                      "episode_outcomes": self.episodes}
            with self.output.open("x", encoding="utf-8") as destination:
                destination.write(json.dumps(_plain(header), allow_nan=False) + "\n")
                with self.output.with_name("transitions.partial.jsonl").open(encoding="utf-8") as source:
                    shutil.copyfileobj(source, destination)
            self.output.with_name("transitions.partial.jsonl").unlink()
        rewards = np.asarray([episode["agent_train_return"] for episode in self.episodes])
        shaping = np.asarray([episode["discounted_agent_shaping_return"] for episode in self.episodes])
        names = sorted({name for episode in self.episodes for name in episode["components"]})
        components = {}
        for name in names:
            values = np.asarray([episode["components"].get(name, np.zeros(self.agents)) for episode in self.episodes])
            components[name] = {"episode_mean": values.mean(0).tolist(), "episode_std": values.std(0).tolist()}
        result = {"eval_agent_train_return_mean": rewards.mean(0).tolist(), "eval_agent_train_return_std": rewards.std(0).tolist(),
                "eval_agent_discounted_shaping_return_mean": shaping.mean(0).tolist(),
                "eval_reward_components_by_agent": components,
                "eval_episode_outcomes": [{key: episode[key] for key in ("episode", "seed", "length", "task_return", "done")} for episode in self.episodes],
                "trace": None if self.output is None else {"file": str(self.output.relative_to(ROOT)),
                    "sha256": _hash(self.output), "transitions": self.steps, "episodes": len(self.episodes)}}
        if str(self.provenance.get("task", "")).startswith("lbf"):
            result["eval_completion_rate"] = float(np.mean([episode["task_return"] >= 1 - 1e-6 for episode in self.episodes]))
            result["eval_capped_completion_time"] = float(np.mean([episode["length"] for episode in self.episodes]))
        return result


class _RecordingEnv:
    def __init__(self, factory, recorder):
        self.base, self.recorder = factory(), recorder
        self.n_agents = self.base.n_agents

    def reset(self, seed=None):
        self.recorder.begin(seed)
        self.obs = np.asarray(self.base.reset(seed=seed), dtype=np.float32)
        return self.obs

    def step(self, actions):
        previous = self.obs.copy()
        obs, task, done, info = self.base.step(actions)
        self.obs = np.asarray(obs, dtype=np.float32)
        self.recorder.pending = {"actions": np.asarray(actions).tolist(), "done": bool(done),
            "observation_before": previous, "observation_after": self.obs.copy(),
            "state_before": info.get("reward_state_before"), "state_after": info.get("reward_state_after"),
            "events": info.get("event_infos", {})}
        return self.obs, task, done, info

    def close(self):
        self.base.close()


def _checkpoint(policy, updater, directory, update, identity):
    output = directory / "checkpoints" / f"update_{update:06d}"
    metadata = output / "metadata.json"
    if metadata.exists():
        saved = _load(metadata)
        if saved["job_identity"] != identity or saved["update"] != update:
            raise RuntimeError("Checkpoint identity collision")
        return saved
    output.mkdir(parents=True, exist_ok=False)
    for name, value in (("actor.pt", policy.actor.state_dict()), ("critic.pt", policy.critic.state_dict()),
                        ("optimizers.pt", {"actor": updater.opt_pi.state_dict(), "critic": updater.opt_v.state_dict()})):
        with (output / name).open("xb") as handle:
            torch.save(value, handle)
    saved = {"job_identity": identity, "update": update, "directory": str(output.relative_to(ROOT)),
             "actor_sha256": _hash(output / "actor.pt"), "critic_sha256": _hash(output / "critic.pt"),
             "optimizers_sha256": _hash(output / "optimizers.pt")}
    _write_json(metadata, saved)
    return saved


def evaluate_policy(policy, reward_fn, factory, config, directory, *, episodes, seed, update,
                    checkpoint, source_sha256, feature_fn):
    trace_path = directory / "transitions.jsonl" if config.record_snapshots else None
    provenance = {"kind": "recorded_transitions", "split": config.split,
        "collection": "actual fixed evaluation of current policy; no reconstruction or extra probe",
        "task": config.task, "horizon": config.horizon, "episodes": episodes,
        "seed": seed, "deterministic_actions": config.eval_deterministic,
        "training_updates": update, "training_environment_steps": update * config.n_envs * config.rollout_len,
        "learner_mode": config.learner_mode, "reward_source_sha256": source_sha256,
        "checkpoint": checkpoint["directory"] + "/actor.pt", "checkpoint_sha256": checkpoint["actor_sha256"],
        "feature_interface": "incentive_aware.rewards.features_from_info"}
    recorder = _TraceRecorder(policy.n_agents if hasattr(policy, "n_agents") else 2, feature_fn,
                              config.gamma, trace_path, provenance)
    meter = _RewardMeter(reward_fn, recorder.agents, recorder)
    was_training = policy.training
    try:
        with _evaluation_rng(seed):
            policy.eval()
            metrics = evaluate_overcooked(policy, meter, config.task, config.horizon,
                episodes, seed, config.eval_deterministic, gamma=config.gamma,
                env_factory_override=lambda: _RecordingEnv(factory, recorder))
        metrics.update(recorder.finish())
    finally:
        policy.train(was_training)
        if recorder.body is not None and not recorder.body.closed:
            recorder.body.close()
    metrics.update(learner_mode=config.learner_mode, evaluation_split=config.split,
                   evaluation_episodes=episodes, evaluation_seed=seed, training_update=update)
    return metrics


def train_job(config: TrainConfig, source: str, output_dir, *, env_factory_override=None,
              reward_fn_override=None, feature_fn_override=None):
    """Run/reuse one immutable-identity policy job; never generate reward code."""
    output = Path(output_dir).resolve()
    results_root = (ROOT / "runs").resolve()
    if not output.is_relative_to(results_root) or output == results_root:
        raise ValueError("Use a job directory inside this repository's runs/ folder")
    if config.split != "final" and any(part in {"final", "heldout", "held_out", "held-out"} for part in output.parts):
        raise ValueError("Development traces cannot be labelled over a held-out/final directory")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("A concrete reward source is required")
    if reward_fn_override is None or feature_fn_override is None:
        from .rewards import ProgramReward, features_from_info, clip_abs
    reward_fn = reward_fn_override if reward_fn_override is not None else ProgramReward(
        source, clip_abs=config.shaping_clip or clip_abs(config.task), n_agents=2)
    feature_fn = feature_fn_override if feature_fn_override is not None else features_from_info
    factory = env_factory_override or _factory(config, record_states=True)
    training_feature_names = getattr(reward_fn, "required_feature_names", None)
    training_factory = env_factory_override or _factory(config, record_states=False, feature_names=training_feature_names)
    source_hash = hashlib.sha256(source.encode()).hexdigest()
    registration = {"schema_version": 1, "learner_version": LEARNER_VERSION, "config": asdict(config),
                    "reward_source_sha256": source_hash, "implementation_sha256": _implementation_sources(),
                    "training_feature_names": None if training_feature_names is None else sorted(training_feature_names),
                    "training_records_full_states": False if env_factory_override is None else "override-controlled",
                    "evaluation_records_full_states": True if env_factory_override is None else "override-controlled",
                    "restart_policy": "fresh seeded attempt; previous partial attempts preserved; not exact mid-rollout resume",
                    "overrides": {"environment": None if env_factory_override is None else type(factory).__module__ + "." + type(factory).__qualname__,
                                  "reward": None if reward_fn_override is None else getattr(reward_fn_override, "__qualname__", type(reward_fn_override).__qualname__)}}
    identity = hashlib.sha256(_bytes(registration)).hexdigest()
    if (output.exists() and not (output / "registration.json").exists()
            and any(path.name != "run.lock" for path in output.iterdir())):
        raise FileExistsError("Refusing to adopt a nonempty unregistered job directory")
    output.mkdir(parents=True, exist_ok=True)
    with _job_lock(output):
        registered = output / "registration.json"
        if registered.exists():
            if _load(registered) != registration:
                raise FileExistsError("Job source/config/implementation changed; choose a new output directory")
        else:
            _write_json(registered, registration)
            _write_json(output / "config.json", asdict(config))
            with (output / "reward.py").open("x", encoding="utf-8") as handle:
                handle.write(source + "\n")
            _write_json(output / "source_sha256.json", registration["implementation_sha256"])
        summary_path = output / "summary.json"
        if summary_path.exists() and _load(summary_path).get("status") == "complete":
            completed = _load(summary_path)
            for name, digest in completed["artifact_sha256"].items():
                if not (output / name).is_file() or _hash(output / name) != digest:
                    raise RuntimeError("Completed job artifact changed: " + name)
            return completed
        attempt_index = 1
        while (output / "attempts" / f"attempt_{attempt_index:04d}").exists():
            attempt_index += 1
        attempt = output / "attempts" / f"attempt_{attempt_index:04d}"
        attempt.mkdir(parents=True, exist_ok=False)
        status = {"status": "running", "job_identity": identity, "config": asdict(config),
                  "source_sha256": source_hash, "attempt": attempt_index,
                  "attempt_directory": str(attempt.relative_to(output))}
        _write_json(summary_path, status, replace=True)
        started, vec = time.monotonic(), None
        try:
            torch.set_num_threads(config.torch_threads)
            set_seed(config.seed, deterministic_torch=config.torch_deterministic)
            device = get_device(config.prefer_cuda)
            vec = make_vec_env([training_factory for _ in range(config.n_envs)], mode=config.vec_mode)
            obs = np.asarray(vec.reset(seed=config.seed), dtype=np.float32)
            envs, agents, obs_dim = obs.shape
            action_dim = int(getattr(training_factory, "act_dim", getattr(getattr(vec, "envs", [None])[0], "act_dim", 6)))
            hidden = (config.hidden_size,) * config.hidden_layers
            if config.learner_mode == "individual":
                policy = IndividualMAPPOPolicy(obs_dim, action_dim, agents, hidden, device=device)
            else:
                policy = MAPPOPolicy(obs_dim, agents * obs_dim, action_dim, hidden, device=device)
                policy.n_agents = agents
            ppo_fields = PPOConfig.__dataclass_fields__
            update_config = PPOConfig(**{name: value for name, value in asdict(config).items() if name in ppo_fields})
            updater = IndividualPPOUpdater(policy, update_config) if config.learner_mode == "individual" else PPOUpdater(policy, update_config)
            meter = _RewardMeter(reward_fn, agents)
            runtime = {"learner_mode": config.learner_mode, "device": str(device), "actual_vec_backend": type(vec).__name__,
                       "n_agents": agents, "obs_dim": obs_dim, "act_dim": action_dim,
                       "hidden_sizes": hidden, "torch_threads": torch.get_num_threads(), "torch_version": torch.__version__}
            _write_json(attempt / "runtime.json", runtime)
            progress_path = attempt / "progress.csv"
            fields = ["iter", "update", "env_steps", "elapsed_seconds", "evaluation_performed",
                      "rollout_task_sum", "rollout_reward_agent_sum", "rollout_shaping_agent_sum", "rollout_reward_components",
                      "loss_policy", "loss_value", "loss_total", "entropy", "approx_kl", "clip_frac",
                      "eval_task_score_mean", "eval_task_score_std", "eval_agent_train_return_mean", "eval_reward_components_by_agent"]
            episode_state = {}
            with progress_path.open("x", encoding="utf-8", newline="") as handle:
                import csv
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                for index in range(config.iterations):
                    update = index + 1
                    meter.reset()
                    if config.learner_mode == "individual":
                        buffer, obs, rollout = collect_individual_rollout(vec, policy, meter, config.rollout_len, obs,
                            gamma=config.gamma, lam=config.gae_lambda)
                    else:
                        buffer, obs, rollout = collect_rollout_vec(vec, policy, meter, config.rollout_len, obs,
                            gamma=config.gamma, lam=config.gae_lambda, episode_state=episode_state)
                    losses = updater.update(buffer)
                    evaluation = {}
                    should_eval = (config.eval_every > 0 and index % config.eval_every == 0) or update == config.iterations
                    checkpoint = None
                    if should_eval or (config.save_every > 0 and update % config.save_every == 0):
                        checkpoint = _checkpoint(policy, updater, attempt, update, identity)
                    if should_eval:
                        directory = attempt / "evaluations" / f"update_{update:06d}"
                        evaluation = evaluate_policy(policy, reward_fn, factory, config, directory,
                            episodes=config.eval_episodes, seed=config.eval_seed + update * 1000,
                            update=update, checkpoint=checkpoint, source_sha256=source_hash, feature_fn=feature_fn)
                        _write_json(directory / "metrics.json", evaluation)
                    row = {"iter": index, "update": update, "env_steps": update * config.n_envs * config.rollout_len,
                           "elapsed_seconds": time.monotonic() - started, "evaluation_performed": bool(evaluation),
                           "rollout_task_sum": meter.task_total,
                           "rollout_reward_agent_sum": (buffer.rewards.sum(axis=(0, 1)).tolist() if config.learner_mode == "individual" else None),
                           "rollout_shaping_agent_sum": meter.shaping_total.tolist(), "rollout_reward_components": meter.components,
                           **{name: losses[name] for name in ("loss_policy", "loss_value", "loss_total", "entropy", "approx_kl", "clip_frac")},
                           **{name: evaluation.get(name) for name in ("eval_task_score_mean", "eval_task_score_std", "eval_agent_train_return_mean", "eval_reward_components_by_agent")}}
                    writer.writerow({name: json.dumps(_plain(value), allow_nan=False) if isinstance(value, (dict, list, np.ndarray)) else value for name, value in row.items()})
                    handle.flush()
            checkpoint = _checkpoint(policy, updater, attempt, config.iterations, identity)
            final = evaluate_policy(policy, reward_fn, factory, config, attempt / "evaluations/terminal",
                episodes=config.final_eval_episodes, seed=config.eval_seed + 1234567,
                update=config.iterations, checkpoint=checkpoint, source_sha256=source_hash, feature_fn=feature_fn)
            _write_json(attempt / "final_eval.json", final)
            artifacts = sorted(path for path in attempt.rglob("*") if path.is_file())
            artifacts += [output / "registration.json", output / "config.json", output / "reward.py", output / "source_sha256.json"]
            completed = {**status, "status": "complete", "elapsed_seconds": time.monotonic() - started,
                         "environment_steps": config.iterations * config.n_envs * config.rollout_len,
                         "final_eval": final, "checkpoint": checkpoint, "runtime": runtime,
                         "progress_csv": str(progress_path.relative_to(ROOT)),
                         "final_eval_path": str((attempt / "final_eval.json").relative_to(ROOT)),
                         "artifact_sha256": {str(path.relative_to(output)): _hash(path) for path in artifacts}}
            completed = _plain(completed)
            _write_json(attempt / "summary.json", completed)
            _write_json(summary_path, completed, replace=True)
            return completed
        except BaseException as exc:
            failed = {**status, "status": "failed", "elapsed_seconds": time.monotonic() - started,
                      "error_type": type(exc).__name__, "error": str(exc)}
            _write_json(attempt / "summary.json", failed)
            _write_json(summary_path, failed, replace=True)
            raise
        finally:
            if vec is not None:
                vec.close()
