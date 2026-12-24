"""MAPPO with agent-specific rewards, returns, values, and actor advantages.

Rewards, value targets, GAE, and actor advantages retain their agent axis. The
shared actor optimizes the mean of the per-agent PPO objectives; the centralized
critic has one value head per fixed agent index. All compared reward programs
use the same learner and observation contract.

No trainer, API call, checkpoint write, or environment creation runs on import.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from torch import nn

from mappo.mappo import MLP, PPOConfig, SharedActor, build_central_obs, get_device


class IndividualMAPPOPolicy(nn.Module):
    """Shared local actor and centralized, agent-indexed value heads.

    Actor observations must distinguish roles when role-specific behavior is
    required. Shared parameters can still cause interference or cancellation;
    agent-specific advantages provide no strategic or performance guarantee.
    """

    def __init__(self, obs_dim: int, act_dim: int, n_agents: int,
                 hidden_sizes: Tuple[int, ...] = (128, 128), device=None,
                 cent_obs_dim: Optional[int] = None):
        super().__init__()
        self.obs_dim, self.act_dim, self.n_agents = int(obs_dim), int(act_dim), int(n_agents)
        if min(self.obs_dim, self.act_dim, self.n_agents) < 1:
            raise ValueError("Policy dimensions must be positive")
        self.cent_obs_dim = int(cent_obs_dim or self.obs_dim * self.n_agents)
        self.hidden_sizes = tuple(hidden_sizes)
        self.device = torch.device(device) if device is not None else get_device()
        self.actor = SharedActor(self.obs_dim, self.act_dim, self.hidden_sizes).to(self.device)
        self.critic = MLP(self.cent_obs_dim, self.hidden_sizes, self.n_agents, activation="tanh").to(self.device)

    @torch.no_grad()
    def act(self, obs_flat, deterministic=False):
        distribution = self.actor.dist(obs_flat.to(self.device))
        actions = distribution.logits.argmax(-1) if deterministic else distribution.sample()
        return actions, distribution.log_prob(actions), distribution.entropy().mean()

    def evaluate_actions(self, obs_flat, actions):
        distribution = self.actor.dist(obs_flat.to(self.device))
        return distribution.log_prob(actions.to(self.device)), distribution.entropy().mean()

    def values(self, central_obs):
        return self.critic(central_obs.to(self.device))  # [batch, agent], never summed.

    def make_optimizers(self, lr_actor, lr_critic):
        return (torch.optim.Adam(self.actor.parameters(), lr=lr_actor),
                torch.optim.Adam(self.critic.parameters(), lr=lr_critic))


def expand_agent_indices(time_env_indices, n_agents):
    """Map flattened (time, env) indices to matching actor-agent sample indices."""
    indices = np.asarray(time_env_indices)
    if indices.ndim != 1 or indices.dtype.kind not in "iu" or np.any(indices < 0) or n_agents < 1:
        raise ValueError("Expected nonnegative integer sample indices and positive agent count")
    return (indices[:, None] * n_agents + np.arange(n_agents)[None, :]).reshape(-1)


class IndividualRolloutBuffer:
    """Time-major storage; every learning scalar is [time, env, agent]."""

    def __init__(self, rollout_len, n_envs, n_agents, obs_dim, act_dim):
        self.T, self.n_envs, self.n_agents = int(rollout_len), int(n_envs), int(n_agents)
        self.obs_dim, self.act_dim = int(obs_dim), int(act_dim)
        if min(self.T, self.n_envs, self.n_agents, self.obs_dim, self.act_dim) < 1:
            raise ValueError("Buffer dimensions must be positive")
        self.cent_obs_dim = self.n_agents * self.obs_dim
        shape = (self.T, self.n_envs, self.n_agents)
        self.obs = np.zeros(shape + (self.obs_dim,), dtype=np.float32)
        self.cent_obs = np.zeros((self.T, self.n_envs, self.cent_obs_dim), dtype=np.float32)
        self.actions = np.zeros(shape, dtype=np.int64)
        self.logp = np.zeros(shape, dtype=np.float32)
        self.rewards = np.zeros(shape, dtype=np.float32)
        self.values = np.zeros(shape, dtype=np.float32)
        self.dones = np.zeros(shape, dtype=bool)
        self.bootstrap_masks = np.zeros(shape, dtype=np.float32)
        self.trace_masks = np.zeros(shape, dtype=np.float32)
        self.next_values = np.full(shape, np.nan, dtype=np.float32)
        self.advantages = np.zeros(shape, dtype=np.float32)
        self.returns = np.zeros(shape, dtype=np.float32)
        self.last_values = None
        self.t, self.ready = 0, False

    @staticmethod
    def _array(value, shape, name):
        array = np.asarray(value)
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"{name} must be a finite array of shape {shape}; no reward broadcasting")
        return array

    def _mask(self, value, name):
        array = np.asarray(value)
        if array.shape == (self.n_envs,):
            array = np.repeat(array[:, None], self.n_agents, axis=1)
        array = self._array(array, (self.n_envs, self.n_agents), name)
        if not np.isin(array, [0, 1]).all():
            raise ValueError(f"{name} must contain only zero/one flags")
        return array.astype(np.float32)

    def add(self, obs, cent_obs, actions, logp, reward_n, done, value_n,
            next_value_n=None, bootstrap_mask=None, trace_mask=None):
        if self.t >= self.T:
            raise RuntimeError("Rollout buffer is full")
        ea = (self.n_envs, self.n_agents)
        done_n = self._mask(done, "done")
        values = {
            "obs": self._array(obs, ea + (self.obs_dim,), "obs"),
            "cent_obs": self._array(cent_obs, (self.n_envs, self.cent_obs_dim), "cent_obs"),
            "actions": self._array(actions, ea, "actions"),
            "logp": self._array(logp, ea, "logp"),
            "rewards": self._array(reward_n, ea, "reward_n"),
            "values": self._array(value_n, ea, "value_n"),
        }
        if (values["actions"].dtype.kind not in "iu" or np.any(values["actions"] < 0)
                or np.any(values["actions"] >= self.act_dim)):
            raise ValueError("Actions must be valid discrete integer indices")
        for name, array in values.items():
            getattr(self, name)[self.t] = array
        self.dones[self.t] = done_n.astype(bool)
        self.bootstrap_masks[self.t] = 1 - done_n if bootstrap_mask is None else self._mask(bootstrap_mask, "bootstrap_mask")
        self.trace_masks[self.t] = 1 - done_n if trace_mask is None else self._mask(trace_mask, "trace_mask")
        if np.any((done_n == 1) & (self.trace_masks[self.t] != 0)):
            raise ValueError("A completed episode cannot continue its GAE trace into an auto-reset episode")
        if next_value_n is not None:
            self.next_values[self.t] = self._array(next_value_n, ea, "next_value_n")
        if np.any((done_n == 1) & (self.bootstrap_masks[self.t] != 0)) and next_value_n is None:
            raise ValueError("Bootstrapping a completed/truncated transition requires its explicit terminal next values")
        self.t += 1
        self.ready = False

    def finish(self, last_values):
        self.last_values = self._array(last_values, (self.n_envs, self.n_agents), "last_values").copy()

    def compute_gae(self, gamma=0.99, lam=0.95):
        if self.t != self.T or self.last_values is None:
            raise RuntimeError("Finish a complete rollout before computing GAE")
        if not 0 <= gamma <= 1 or not 0 <= lam <= 1:
            raise ValueError("GAE discount and lambda must be in [0,1]")
        advantage = np.zeros((self.n_envs, self.n_agents), dtype=np.float32)
        for step in reversed(range(self.T)):
            fallback = self.last_values if step == self.T - 1 else self.values[step + 1]
            next_value = np.where(np.isnan(self.next_values[step]), fallback, self.next_values[step])
            delta = self.rewards[step] + gamma * self.bootstrap_masks[step] * next_value - self.values[step]
            advantage = delta + gamma * lam * self.trace_masks[step] * advantage
            self.advantages[step] = advantage
        self.returns = self.advantages + self.values
        if not np.isfinite(self.returns).all() or not np.isfinite(self.advantages).all():
            raise ValueError("Non-finite agent-specific targets")
        self.ready = True

    def actor_arrays(self):
        if not self.ready:
            raise RuntimeError("Compute GAE before consuming training samples")
        count = self.T * self.n_envs * self.n_agents
        return {"obs": self.obs.reshape(count, self.obs_dim), "actions": self.actions.reshape(count),
                "logp": self.logp.reshape(count), "advantages": self.advantages.reshape(count)}


class IndividualPPOUpdater:
    """PPO on each actor's own advantage and corresponding centralized value head."""

    def __init__(self, policy: IndividualMAPPOPolicy, cfg: PPOConfig):
        self.policy, self.cfg = policy, cfg
        self.opt_pi, self.opt_v = policy.make_optimizers(cfg.lr_actor, cfg.lr_critic)

    def update(self, buffer: IndividualRolloutBuffer) -> Dict[str, float]:
        if buffer.n_agents != self.policy.n_agents:
            raise ValueError("Policy and rollout agent counts differ")
        cfg, device = self.cfg, self.policy.device
        actor = buffer.actor_arrays()
        advantage = actor["advantages"].copy()
        # Normalize jointly, not separately within each agent: constant but
        # opposite agent advantages must not both be normalized to zero.
        if cfg.normalize_adv:
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        tensors = {name: torch.as_tensor(value, device=device,
                    dtype=torch.int64 if name == "actions" else torch.float32)
                   for name, value in {**actor, "advantages": advantage}.items()}
        samples, agents = buffer.T * buffer.n_envs, buffer.n_agents
        central = torch.as_tensor(buffer.cent_obs.reshape(samples, -1), device=device)
        targets = torch.as_tensor(buffer.returns.reshape(samples, agents), device=device)
        old_values = torch.as_tensor(buffer.values.reshape(samples, agents), device=device)
        minibatch = cfg.minibatch_size if cfg.minibatch_size > 0 else samples
        if cfg.update_epochs < 1:
            raise ValueError("At least one PPO optimization epoch is required")
        logs = {key: [] for key in ("loss_total", "loss_policy", "loss_value", "entropy", "approx_kl", "clip_frac")}
        stopped = False
        for _ in range(cfg.update_epochs):
            order = np.random.permutation(samples)
            for start in range(0, samples, minibatch):
                te = order[start:start + minibatch]
                ai = torch.as_tensor(expand_agent_indices(te, agents), device=device)
                ti = torch.as_tensor(te, device=device)
                new_logp, entropy = self.policy.evaluate_actions(tensors["obs"][ai], tensors["actions"][ai])
                ratio = torch.exp(new_logp - tensors["logp"][ai])
                own_advantage = tensors["advantages"][ai]
                surrogate = torch.minimum(ratio * own_advantage,
                    ratio.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps) * own_advantage)
                policy_loss = -surrogate.mean()
                predicted = self.policy.values(central[ti])
                clipped = old_values[ti] + (predicted - old_values[ti]).clamp(-cfg.vf_clip_eps, cfg.vf_clip_eps)
                value_loss = 0.5 * torch.maximum((predicted - targets[ti]).square(),
                                               (clipped - targets[ti]).square()).mean()
                total = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy
                if not torch.isfinite(total):
                    raise ValueError("Non-finite PPO loss")
                self.opt_pi.zero_grad(set_to_none=True)
                self.opt_v.zero_grad(set_to_none=True)
                total.backward()
                nn.utils.clip_grad_norm_(self.policy.actor.parameters(), cfg.max_grad_norm, error_if_nonfinite=True)
                nn.utils.clip_grad_norm_(self.policy.critic.parameters(), cfg.max_grad_norm, error_if_nonfinite=True)
                self.opt_pi.step()
                self.opt_v.step()
                kl = (tensors["logp"][ai] - new_logp).mean().detach()
                values = {"loss_total": total, "loss_policy": policy_loss, "loss_value": value_loss,
                          "entropy": entropy, "approx_kl": kl,
                          "clip_frac": ((ratio - 1).abs() > cfg.clip_eps).float().mean()}
                for key, value in values.items():
                    logs[key].append(float(value.detach().cpu()))
                if cfg.target_kl is not None and float(kl.cpu()) > 1.5 * cfg.target_kl:
                    stopped = True
                    break
            if stopped:
                break
        return {key: float(np.mean(values)) for key, values in logs.items()}


@torch.no_grad()
def collect_individual_rollout(vec_env, policy, reward_fn, rollout_len, obs_init, *,
                               gamma=0.99, lam=0.95, bootstrap_on_truncation=False):
    """Collect vector rewards without summing away their agent assignment.

    The existing vector wrappers auto-reset and return episode ``done`` flags.
    By default these finite-horizon episodes are terminal. Optional time-limit
    bootstrapping requires info['truncated'] and the true terminal_observation;
    it never bootstraps from the auto-reset observation or continues its trace.
    This minimal collector logs rollout totals, not partial episode means.
    """
    obs = np.asarray(obs_init, dtype=np.float32)
    if obs.ndim != 3 or obs.shape[1:] != (policy.n_agents, policy.obs_dim):
        raise ValueError("Initial observations must have shape [env, agent, obs_dim]")
    environments, agents, obs_dim = obs.shape
    buffer = IndividualRolloutBuffer(rollout_len, environments, agents, obs_dim, policy.act_dim)
    value = policy.values(torch.as_tensor(build_central_obs(obs), device=policy.device)).cpu().numpy()
    completed = 0
    for _ in range(rollout_len):
        actions, logp, _ = policy.act(torch.as_tensor(obs.reshape(-1, obs_dim), device=policy.device))
        actions = actions.cpu().numpy().reshape(environments, agents)
        next_obs, task_rewards, done, infos = vec_env.step(actions)
        next_obs = np.asarray(next_obs, dtype=np.float32)
        done = np.asarray(done, dtype=bool)
        if next_obs.shape != obs.shape or done.shape != (environments,) or len(infos) != environments:
            raise ValueError("Vector environment transition dimensions changed")
        rewards = np.zeros((environments, agents), dtype=np.float32)
        for index in range(environments):
            reward, _logs = reward_fn(float(task_rewards[index]), infos[index])
            rewards[index] = buffer._array(reward, (agents,), "reward_fn per-agent output")
        next_values = policy.values(torch.as_tensor(build_central_obs(next_obs), device=policy.device)).cpu().numpy()
        bootstrap = np.repeat((~done)[:, None], agents, axis=1).astype(np.float32)
        transition_next_values = next_values.copy()
        if bootstrap_on_truncation:
            for index, info in enumerate(infos):
                if done[index] and info.get("truncated", False) and not info.get("terminated", False):
                    if "terminal_observation" not in info:
                        raise ValueError("Time-limit bootstrap requires the actual terminal_observation")
                    terminal = buffer._array(info["terminal_observation"], (agents, obs_dim), "terminal_observation")
                    transition_next_values[index] = policy.values(torch.as_tensor(terminal.reshape(1, -1),
                        dtype=torch.float32, device=policy.device)).cpu().numpy()[0]
                    bootstrap[index] = 1
        buffer.add(obs, build_central_obs(obs), actions, logp.cpu().numpy().reshape(environments, agents),
                   rewards, done, value, next_value_n=transition_next_values,
                   bootstrap_mask=bootstrap, trace_mask=np.repeat((~done)[:, None], agents, axis=1))
        completed += int(done.sum())
        obs, value = next_obs, next_values
    buffer.finish(value)
    buffer.compute_gae(gamma, lam)
    return buffer, obs, {"environment_steps": rollout_len * environments, "completed_episodes": completed,
        "reward_agent_sum": buffer.rewards.sum(axis=(0, 1)).tolist(),
        "reward_team_sum": float(buffer.rewards.sum())}
