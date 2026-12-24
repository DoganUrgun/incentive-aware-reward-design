"""Evaluate native task return and recorded reward/behavior statistics.

This evaluator is shared across all reward conditions. Task return is measured
from the simulator; shaped reward is logged separately from the evaluation score.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional
import numpy as np
import torch
from mappo import MAPPOPolicy
from overcooked.envs import OvercookedMAEnv
from overcooked.rewards import parse_overcooked_reward_components

FIXED_BEHAVIOR_NAMES = ("invalid_load", "joint_load", "blocked_move", "idle", "success")

def extract_delivery_count_from_info(info: Dict[str, Any]) -> float:
    """Read soup deliveries from done-step episode info."""
    if not isinstance(info, dict):
        return 0.0

    episode = info.get("episode")
    if not isinstance(episode, dict):
        return 0.0

    stats = episode.get("ep_game_stats")
    if not isinstance(stats, dict):
        return 0.0

    by_agent = stats.get("soup_delivery")
    if not isinstance(by_agent, (list, tuple)):
        return 0.0

    total = 0
    for values in by_agent:
        if isinstance(values, (list, tuple)):
            total += len(values)
    return float(total)


def _shaping_vector(reward_by_agent: np.ndarray, sparse_by_agent: np.ndarray,
                    reward_logs: Dict[str, Any]) -> np.ndarray:
    """Recover the actual additive shaping contribution, excluding task reward.

    Reward adapters provide ``shaping_by_agent`` explicitly. For reward
    functions returning the complete training reward, subtract the simulator's
    actual per-agent sparse split rather than assuming a shared split.
    """
    if isinstance(reward_logs, dict) and "shaping_by_agent" in reward_logs:
        shaping = np.asarray(reward_logs["shaping_by_agent"], dtype=np.float64).reshape(-1)
        if shaping.shape != reward_by_agent.shape or not np.all(np.isfinite(shaping)):
            raise ValueError("shaping_by_agent must be a finite vector matching the reward shape")
        return shaping
    return reward_by_agent.astype(np.float64) - np.asarray(sparse_by_agent, dtype=np.float64)


def _coordination_diagnostics(shaping_steps, action_steps, gamma: float) -> Dict[str, float]:
    """Shaping-only diagnostics; descriptive proxies, not strategic guarantees."""
    shaping = np.asarray(shaping_steps, dtype=np.float64)
    actions = np.asarray(action_steps, dtype=np.int64)
    empty = {"payoff_imbalance": 0.0, "incentive_alignment": 0.0, "action_coupling": 0.0}
    if shaping.ndim != 2 or shaping.shape[0] == 0 or shaping.shape[1] < 2:
        return empty
    if actions.shape != shaping.shape or not np.all(np.isfinite(shaping)):
        raise ValueError("Expected finite shaping and matching [time, agent] action arrays")
    if not np.isfinite(gamma) or not 0.0 <= gamma <= 1.0:
        raise ValueError("Diagnostic gamma must be between zero and one")

    n_agents = shaping.shape[1]
    discounted = np.power(float(gamma), np.arange(shaping.shape[0])) @ shaping
    disparity = sum(abs(discounted[i] - discounted[j])
                    for i in range(n_agents) for j in range(i + 1, n_agents))
    imbalance = disparity / ((n_agents - 1) * np.abs(discounted).sum() + 1e-8)
    correlations, couplings = [], []
    for i in range(n_agents):
        for j in range(i + 1, n_agents):
            first, second = shaping[:, i], shaping[:, j]
            if first.size < 2 or np.var(first) < 1e-12 or np.var(second) < 1e-12:
                correlations.append(0.0)  # Pearson is undefined for constant signals.
            else:
                corr = float(np.corrcoef(first, second)[0, 1])
                correlations.append(float(np.clip(corr, -1.0, 1.0)) if np.isfinite(corr) else 0.0)

            _, index_i = np.unique(actions[:, i], return_inverse=True)
            _, index_j = np.unique(actions[:, j], return_inverse=True)
            joint = np.zeros((index_i.max() + 1, index_j.max() + 1), dtype=np.float64)
            np.add.at(joint, (index_i, index_j), 1.0)
            joint /= joint.sum()
            p_i, p_j = joint.sum(axis=1), joint.sum(axis=0)
            h_i = -np.sum(p_i[p_i > 0] * np.log(p_i[p_i > 0]))
            h_j = -np.sum(p_j[p_j > 0] * np.log(p_j[p_j > 0]))
            if min(h_i, h_j) < 1e-12:
                couplings.append(0.0)
            else:
                independent = p_i[:, None] * p_j[None, :]
                positive = joint > 0
                mi = np.sum(joint[positive] * np.log(joint[positive] / independent[positive]))
                couplings.append(float(np.clip(mi / np.sqrt(h_i * h_j), 0.0, 1.0)))
    return {"payoff_imbalance": float(imbalance),
            "incentive_alignment": float(np.mean(correlations)),
            "action_coupling": float(np.mean(couplings))}


def _fixed_behavior_summary(episodes, lengths, widths):
    """Aggregate fixed simulator flags; vector counts and rates stay distinct.

    episode_mean counts agent events for vector flags, environment events for
    scalar flags. step_mean divides that count by environment timesteps;
    normalized_step_rate also divides by the number of agent flags (when
    applicable), giving a rate in [0,1]. Missing task-specific features are
    omitted rather than presented as measured zeroes.
    """
    result = {}
    for name, width in sorted(widths.items()):
        steps = [episode.get(name, [0.0] * int(length))
                 for episode, length in zip(episodes, lengths)]
        totals = np.asarray([sum(values) for values in steps], dtype=np.float64)
        values = np.asarray([value for episode in steps for value in episode], dtype=np.float64)
        result[name] = {
            "episode_mean": float(np.mean(totals)) if totals.size else 0.0,
            "episode_std": float(np.std(totals)) if totals.size else 0.0,
            "step_mean": float(np.mean(values)) if values.size else 0.0,
            "step_std": float(np.std(values)) if values.size else 0.0,
            "normalized_step_rate": float(np.mean(values) / width) if values.size else 0.0,
            "episode_any_fraction": float(np.mean(totals > 0.0)) if totals.size else 0.0,
            "unit": "agent_flag_count" if width > 1 else "environment_flag_count",
            "flags_per_step": int(width),
            "environment_steps": int(values.size),
        }
    return result


@torch.no_grad()
def evaluate_overcooked(
    policy: MAPPOPolicy,
    reward_fn,
    layout_name: str,
    horizon: int,
    n_episodes: int,
    seed: int,
    deterministic: bool,
    gamma: float = 0.99,
    env_factory_override: Optional[Callable[[], Any]] = None,
) -> Dict[str, Any]:
    """Evaluate policy and report objective + cooperation-proxy metrics.

    Notes
    - TASK_SCORE in this project is the environment objective reward (Overcooked sparse reward).
      Concretely: `ep_sparse` below.
    - Cooperation/game-theory proxies are computed from:
        (a) per-agent additive shaping only, excluding the sparse task reward
        (b) per-step action pairs (a0, a1) chosen by the policy
    """
    env = env_factory_override() if env_factory_override is not None else OvercookedMAEnv(
        layout_name=layout_name,
        horizon=horizon,
        info_level=0,
        suppress_output=True,
    )
    device = policy.device
    n_agents = int(getattr(env, "n_agents", 2))

    sparse_returns: List[float] = []
    shaped_returns: List[float] = []
    train_returns: List[float] = []
    scoring_deliveries: List[float] = []
    invalid_deliveries: List[float] = []
    delivery_events: List[float] = []
    lengths: List[int] = []

    score_rates: List[float] = []
    payoff_imbalances: List[float] = []
    incentive_alignments: List[float] = []
    action_couplings: List[float] = []
    component_episodes: List[Dict[str, List[float]]] = []
    behavior_episodes: List[Dict[str, List[float]]] = []
    behavior_widths: Dict[str, int] = {}

    try:
        for episode_idx in range(int(n_episodes)):
            obs = env.reset(seed=seed + 10_000 + episode_idx)

            if hasattr(reward_fn, "on_episode_reset"):
                try:
                    reward_fn.on_episode_reset(episode_idx)
                except Exception:
                    pass

            ep_sparse = 0.0
            ep_shaped = 0.0
            ep_train = 0.0
            ep_len = 0
            ep_scoring_deliveries = 0.0
            ep_invalid_deliveries = 0.0
            ep_delivery_events = 0.0

            ep_shaping_steps, ep_action_steps = [], []
            ep_components: Dict[str, List[float]] = {}
            ep_behavior: Dict[str, List[float]] = {}

            for _ in range(int(horizon)):
                obs_flat = obs.reshape(n_agents, -1)
                actions_flat, _logp, _ent = policy.act(
                    torch.as_tensor(obs_flat, dtype=torch.float32, device=device),
                    deterministic=bool(deterministic),
                )
                action_n = actions_flat.cpu().numpy().astype(np.int64)

                obs, r_step, done, info = env.step(action_n)

                # Fixed, task-defined behavioral instrumentation, shared by all
                # methods at evaluation. Candidate code cannot request metrics.
                behavior = info.get("reward_features", {})
                for values in ep_behavior.values():
                    values.append(0.0)
                for name in FIXED_BEHAVIOR_NAMES:
                    if name not in behavior:
                        continue
                    flags = np.asarray(behavior[name], dtype=np.float64).reshape(-1)
                    if flags.size not in (1, n_agents) or not np.isfinite(flags).all():
                        raise ValueError(f"Behavior flag {name} must be finite scalar or per-agent vector")
                    if name in behavior_widths and behavior_widths[name] != flags.size:
                        raise ValueError(f"Behavior flag {name} changed dimensionality")
                    behavior_widths[name] = int(flags.size)
                    ep_behavior.setdefault(name, [0.0] * (ep_len + 1))[-1] = float(np.sum(flags > 0.0))

                sparse_by_agent, _env_shaped = parse_overcooked_reward_components(r_step, info, n_agents=n_agents)
                reward_n, _reward_logs = reward_fn(float(r_step), info)
                reward_by_agent = np.asarray(reward_n, dtype=np.float32).reshape(-1)
                if reward_by_agent.size != n_agents or not np.all(np.isfinite(reward_by_agent)):
                    raise ValueError("Reward must be a finite vector with one entry per agent")
                _reward_logs = _reward_logs if isinstance(_reward_logs, dict) else {}
                shaping_by_agent = _shaping_vector(reward_by_agent, sparse_by_agent, _reward_logs)
                components = _reward_logs.get("reward_components") or {"shaping": shaping_by_agent}
                if not isinstance(components, dict):
                    raise ValueError("reward_components must map names to additive contributions")
                for values in ep_components.values():
                    values.append(0.0)
                for name, values in components.items():
                    component = np.asarray(values, dtype=np.float64).reshape(-1)
                    if not np.all(np.isfinite(component)):
                        raise ValueError("Reward component contributions must be finite")
                    ep_components.setdefault(str(name), [0.0] * (ep_len + 1))[-1] = float(component.sum())

                # Delivery accounting:
                # - scoring deliveries come from sparse reward (>0 for delivering valid orders)
                # - delivery events come from event flags
                # - invalid deliveries are event deliveries with zero sparse score
                event_infos = info.get("event_infos", {}) if isinstance(info, dict) else {}
                if not isinstance(event_infos, dict):
                    event_infos = {}
                soup_delivery = event_infos.get("soup_delivery", [False] * n_agents)
                if isinstance(soup_delivery, (list, tuple, np.ndarray)):
                    delivery_flags = np.asarray(soup_delivery, dtype=np.float32).reshape(-1)
                    delivery_event_count = float(np.sum(delivery_flags > 0.0))
                else:
                    delivery_event_count = 1.0 if bool(soup_delivery) else 0.0

                sparse_arr = np.asarray(sparse_by_agent, dtype=np.float32).reshape(-1)
                scoring_delivery_count = float(info.get("task_deliveries", np.sum(sparse_arr > 0.0)))

                ep_scoring_deliveries += scoring_delivery_count
                ep_delivery_events += delivery_event_count
                ep_invalid_deliveries += float(info.get("invalid_deliveries", max(delivery_event_count - scoring_delivery_count, 0.0)))

                ep_sparse += float(np.sum(sparse_by_agent))
                ep_shaped += float(np.sum(shaping_by_agent))
                ep_train += float(np.sum(reward_by_agent))
                ep_len += 1
                ep_shaping_steps.append(shaping_by_agent.copy())
                ep_action_steps.append(action_n.copy())

                if done:
                    break

            sparse_returns.append(ep_sparse)
            shaped_returns.append(ep_shaped)
            train_returns.append(ep_train)
            scoring_deliveries.append(ep_scoring_deliveries)
            invalid_deliveries.append(ep_invalid_deliveries)
            delivery_events.append(ep_delivery_events)
            lengths.append(ep_len)
            component_episodes.append(ep_components)
            behavior_episodes.append(ep_behavior)

            # ----------------------------
            # Per-episode derived metrics
            # ----------------------------
            # SCORE_RATE = TASK_SCORE / episode_length
            score_rates.append(float(ep_sparse / max(ep_len, 1)))

            diagnostics = _coordination_diagnostics(ep_shaping_steps, ep_action_steps, gamma)
            payoff_imbalances.append(diagnostics["payoff_imbalance"])
            incentive_alignments.append(diagnostics["incentive_alignment"])
            action_couplings.append(diagnostics["action_coupling"])

    finally:
        env.close()

    sparse_arr = np.asarray(sparse_returns, dtype=np.float32)
    shaped_arr = np.asarray(shaped_returns, dtype=np.float32)
    train_arr = np.asarray(train_returns, dtype=np.float32)
    scoring_deliv_arr = np.asarray(scoring_deliveries, dtype=np.float32)
    invalid_deliv_arr = np.asarray(invalid_deliveries, dtype=np.float32)
    delivery_event_arr = np.asarray(delivery_events, dtype=np.float32)
    len_arr = np.asarray(lengths, dtype=np.float32)
    score_rate_arr = np.asarray(score_rates, dtype=np.float32)
    payoff_imb_arr = np.asarray(payoff_imbalances, dtype=np.float32)
    incent_align_arr = np.asarray(incentive_alignments, dtype=np.float32)
    action_couple_arr = np.asarray(action_couplings, dtype=np.float32)
    component_stats = {}
    names = sorted({name for episode in component_episodes for name in episode})
    for name in names:
        steps = [episode.get(name, [0.0] * int(length))
                 for episode, length in zip(component_episodes, lengths)]
        totals = np.asarray([sum(values) for values in steps], dtype=np.float64)
        values = np.asarray([value for episode in steps for value in episode], dtype=np.float64)
        component_stats[name] = {
            "episode_mean": float(np.mean(totals)), "episode_std": float(np.std(totals)),
            "step_mean": float(np.mean(values)) if values.size else 0.0,
            "step_std": float(np.std(values)) if values.size else 0.0,
            "nonzero_fraction": float(np.mean(values != 0.0)) if values.size else 0.0,
        }

    return {
        "eval_diagnostics_version": "shaping_only_v2",
        "eval_diagnostic_gamma": float(gamma),
        "eval_reward_components": component_stats,
        "eval_behavior": _fixed_behavior_summary(behavior_episodes, lengths, behavior_widths),
        "eval_sparse_mean": float(np.mean(sparse_arr)) if sparse_arr.size else 0.0,
        "eval_sparse_std": float(np.std(sparse_arr)) if sparse_arr.size else 0.0,
        "eval_sparse_min": float(np.min(sparse_arr)) if sparse_arr.size else 0.0,
        "eval_sparse_max": float(np.max(sparse_arr)) if sparse_arr.size else 0.0,
        # Game-agnostic naming alias (TASK_SCORE == sparse objective in this project).
        "eval_task_score_mean": float(np.mean(sparse_arr)) if sparse_arr.size else 0.0,
        "eval_task_score_std": float(np.std(sparse_arr)) if sparse_arr.size else 0.0,
        "eval_task_score_min": float(np.min(sparse_arr)) if sparse_arr.size else 0.0,
        "eval_task_score_max": float(np.max(sparse_arr)) if sparse_arr.size else 0.0,
        "eval_score_rate_mean": float(np.mean(score_rate_arr)) if score_rate_arr.size else 0.0,
        "eval_score_rate_std": float(np.std(score_rate_arr)) if score_rate_arr.size else 0.0,
        "eval_score_rate_min": float(np.min(score_rate_arr)) if score_rate_arr.size else 0.0,
        "eval_score_rate_max": float(np.max(score_rate_arr)) if score_rate_arr.size else 0.0,
        "eval_payoff_imbalance_mean": float(np.mean(payoff_imb_arr)) if payoff_imb_arr.size else 0.0,
        "eval_payoff_imbalance_std": float(np.std(payoff_imb_arr)) if payoff_imb_arr.size else 0.0,
        "eval_payoff_imbalance_min": float(np.min(payoff_imb_arr)) if payoff_imb_arr.size else 0.0,
        "eval_payoff_imbalance_max": float(np.max(payoff_imb_arr)) if payoff_imb_arr.size else 0.0,
        "eval_incentive_alignment_mean": float(np.mean(incent_align_arr)) if incent_align_arr.size else 0.0,
        "eval_incentive_alignment_std": float(np.std(incent_align_arr)) if incent_align_arr.size else 0.0,
        "eval_incentive_alignment_min": float(np.min(incent_align_arr)) if incent_align_arr.size else 0.0,
        "eval_incentive_alignment_max": float(np.max(incent_align_arr)) if incent_align_arr.size else 0.0,
        "eval_action_coupling_mean": float(np.mean(action_couple_arr)) if action_couple_arr.size else 0.0,
        "eval_action_coupling_std": float(np.std(action_couple_arr)) if action_couple_arr.size else 0.0,
        "eval_action_coupling_min": float(np.min(action_couple_arr)) if action_couple_arr.size else 0.0,
        "eval_action_coupling_max": float(np.max(action_couple_arr)) if action_couple_arr.size else 0.0,
        "eval_shaped_mean": float(np.mean(shaped_arr)) if shaped_arr.size else 0.0,
        "eval_shaped_std": float(np.std(shaped_arr)) if shaped_arr.size else 0.0,
        "eval_train_mean": float(np.mean(train_arr)) if train_arr.size else 0.0,
        "eval_deliveries_mean": float(np.mean(scoring_deliv_arr)) if scoring_deliv_arr.size else 0.0,
        "eval_invalid_deliveries_mean": float(np.mean(invalid_deliv_arr)) if invalid_deliv_arr.size else 0.0,
        "eval_delivery_events_mean": float(np.mean(delivery_event_arr)) if delivery_event_arr.size else 0.0,
        "eval_len_mean": float(np.mean(len_arr)) if len_arr.size else 0.0,
    }
