"""
mappo/mappo.py

MAPPO core (environment agnostic).

This file implements a clean, correct MAPPO baseline for homogeneous discrete actions:
  - Shared actor: decentralized policy pi(a | o_i)
  - Centralized critic: V(s) using concatenated observations
  - PPO update with:
      - multiple epochs
      - minibatches
      - clipped surrogate objective
      - value clipping
      - entropy bonus
      - gradient clipping

It does NOT depend on Overcooked or any other specific environment.
"""

import random
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


# -----------------------------------------------------------------------------
# Reproducibility / device
# -----------------------------------------------------------------------------


def set_seed(seed: int, deterministic_torch: bool = False) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic_torch:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(prefer_cuda: bool = True, explicit: Optional[str] = None) -> torch.device:
    if explicit is not None:
        return torch.device(explicit)
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _orthogonal_init_(m: nn.Module, gain: float = 1.0) -> None:
    if isinstance(m, nn.Linear):
        nn.init.orthogonal_(m.weight, gain=gain)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0.0)


# -----------------------------------------------------------------------------
# Networks
# -----------------------------------------------------------------------------


class MLP(nn.Module):
    """Simple feedforward MLP."""

    def __init__(self, in_dim: int, hidden_sizes: Tuple[int, ...], out_dim: int, activation: str = "tanh"):
        super().__init__()
        in_dim = int(in_dim)
        out_dim = int(out_dim)
        hidden_sizes = tuple(int(h) for h in hidden_sizes)

        if activation.lower() == "tanh":
            act_cls = nn.Tanh
        elif activation.lower() == "relu":
            act_cls = nn.ReLU
        else:
            raise ValueError(f"Unknown activation: {activation!r}")

        layers = []
        d = in_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(d, h))
            layers.append(act_cls())
            d = h
        layers.append(nn.Linear(d, out_dim))

        self.net = nn.Sequential(*layers)
        self.net.apply(lambda mod: _orthogonal_init_(mod, gain=1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SharedActor(nn.Module):
    """Shared discrete policy for all agents."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes: Tuple[int, ...]):
        super().__init__()
        self.mlp = MLP(obs_dim, hidden_sizes, act_dim, activation="tanh")

        # PPO convention: smaller init for last layer improves early stability.
        last_linear = None
        for m in self.mlp.net.modules():
            if isinstance(m, nn.Linear):
                last_linear = m
        if last_linear is not None:
            nn.init.orthogonal_(last_linear.weight, gain=0.01)
            if last_linear.bias is not None:
                nn.init.constant_(last_linear.bias, 0.0)

    def dist(self, obs: torch.Tensor) -> Categorical:
        logits = self.mlp(obs)
        return Categorical(logits=logits)


class CentralCritic(nn.Module):
    """Centralized value function V(s)."""

    def __init__(self, cent_obs_dim: int, hidden_sizes: Tuple[int, ...]):
        super().__init__()
        self.mlp = MLP(cent_obs_dim, hidden_sizes, 1, activation="tanh")

        last_linear = None
        for m in self.mlp.net.modules():
            if isinstance(m, nn.Linear):
                last_linear = m
        if last_linear is not None:
            nn.init.orthogonal_(last_linear.weight, gain=1.0)
            if last_linear.bias is not None:
                nn.init.constant_(last_linear.bias, 0.0)

    def forward(self, cent_obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(cent_obs)  # [B, 1]


class MAPPOPolicy(nn.Module):
    """Shared actor + central critic."""

    def __init__(
        self,
        obs_dim: int,
        cent_obs_dim: int,
        act_dim: int,
        hidden_sizes: Tuple[int, ...] = (128, 128),
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.cent_obs_dim = int(cent_obs_dim)
        self.act_dim = int(act_dim)
        self.hidden_sizes = tuple(int(h) for h in hidden_sizes)

        self.device = device or get_device()
        self.actor = SharedActor(self.obs_dim, self.act_dim, self.hidden_sizes).to(self.device)
        self.critic = CentralCritic(self.cent_obs_dim, self.hidden_sizes).to(self.device)

    @torch.no_grad()
    def act(self, obs_flat: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample (or take argmax) from the policy.

        Args:
          obs_flat: [B, obs_dim]
        Returns:
          actions: [B] int64
          logp:    [B] float32
          entropy: scalar tensor
        """
        obs_flat = obs_flat.to(self.device)
        dist = self.actor.dist(obs_flat)
        if deterministic:
            actions = torch.argmax(dist.logits, dim=-1)
        else:
            actions = dist.sample()
        logp = dist.log_prob(actions)
        entropy = dist.entropy().mean()
        return actions, logp, entropy

    def evaluate_actions(self, obs_flat: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        obs_flat = obs_flat.to(self.device)
        actions = actions.to(self.device)
        dist = self.actor.dist(obs_flat)
        logp = dist.log_prob(actions)
        entropy = dist.entropy().mean()
        return logp, entropy

    def values(self, cent_obs_flat: torch.Tensor) -> torch.Tensor:
        cent_obs_flat = cent_obs_flat.to(self.device)
        v = self.critic(cent_obs_flat).squeeze(-1)
        return v

    def make_optimizers(self, lr_actor: float, lr_critic: float) -> Tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
        opt_pi = torch.optim.Adam(self.actor.parameters(), lr=float(lr_actor))
        opt_v = torch.optim.Adam(self.critic.parameters(), lr=float(lr_critic))
        return opt_pi, opt_v


# -----------------------------------------------------------------------------
# Helpers: centralized obs
# -----------------------------------------------------------------------------


def build_central_obs(obs: np.ndarray) -> np.ndarray:
    """Concatenate per-agent observations.

    obs shape: [n_envs, n_agents, obs_dim]
    output:    [n_envs, n_agents*obs_dim]
    """
    obs = np.asarray(obs, dtype=np.float32)
    if obs.ndim != 3:
        raise ValueError(f"Expected obs with shape [n_envs, n_agents, obs_dim], got {obs.shape}")
    return obs.reshape(obs.shape[0], -1).astype(np.float32, copy=False)


def _extract_soup_delivery_count(info: Dict[str, Any]) -> float:
    """Extract soup delivery count from Overcooked episode info.

    When a vectorized env auto-resets, done-step info usually contains:
      info["episode"]["ep_game_stats"]["soup_delivery"]
    where each agent has a list of delivery timesteps.
    """

    if not isinstance(info, dict):
        return 0.0

    episode = info.get("episode", {})
    if not isinstance(episode, dict):
        return 0.0

    game_stats = episode.get("ep_game_stats", {})
    if not isinstance(game_stats, dict):
        return 0.0

    deliveries = game_stats.get("soup_delivery")
    if not isinstance(deliveries, (list, tuple)):
        return 0.0

    total = 0
    for by_agent in deliveries:
        if isinstance(by_agent, (list, tuple)):
            total += len(by_agent)
    return float(total)


# -----------------------------------------------------------------------------
# Rollout buffer
# -----------------------------------------------------------------------------


class RolloutBuffer:
    """On-policy rollout storage for vectorized envs."""

    def __init__(self, rollout_len: int, n_envs: int, n_agents: int, obs_dim: int, act_dim: int):
        self.T = int(rollout_len)
        self.n_envs = int(n_envs)
        self.n_agents = int(n_agents)
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.cent_obs_dim = int(n_agents * obs_dim)

        # Storage is time-major.
        self.obs = np.zeros((self.T, self.n_envs, self.n_agents, self.obs_dim), dtype=np.float32)
        self.cent_obs = np.zeros((self.T, self.n_envs, self.cent_obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.T, self.n_envs, self.n_agents), dtype=np.int64)
        self.logp = np.zeros((self.T, self.n_envs, self.n_agents), dtype=np.float32)
        self.rewards = np.zeros((self.T, self.n_envs), dtype=np.float32)  # team reward
        self.dones = np.zeros((self.T, self.n_envs), dtype=np.bool_)
        self.values = np.zeros((self.T, self.n_envs), dtype=np.float32)

        self.advantages = np.zeros((self.T, self.n_envs), dtype=np.float32)
        self.returns = np.zeros((self.T, self.n_envs), dtype=np.float32)
        self.last_values = np.zeros((self.n_envs,), dtype=np.float32)

        self.t = 0

    def add(
        self,
        obs: np.ndarray,
        cent_obs: np.ndarray,
        actions: np.ndarray,
        logp: np.ndarray,
        reward_team: np.ndarray,
        done: np.ndarray,
        value: np.ndarray,
    ) -> None:
        """Store one timestep for all envs."""
        if self.t >= self.T:
            raise RuntimeError("RolloutBuffer is full")

        self.obs[self.t] = obs
        self.cent_obs[self.t] = cent_obs
        self.actions[self.t] = actions
        self.logp[self.t] = logp
        self.rewards[self.t] = reward_team
        self.dones[self.t] = done
        self.values[self.t] = value

        self.t += 1

    def finish(self, last_values: np.ndarray) -> None:
        self.last_values = np.asarray(last_values, dtype=np.float32).reshape(self.n_envs)

    def compute_gae(self, gamma: float = 0.99, lam: float = 0.95) -> None:
        """Compute GAE advantages and returns.

        For each environment separately:
          delta_t = r_t + gamma * (1-done_t) * V_{t+1} - V_t
          A_t     = delta_t + gamma * lam * (1-done_t) * A_{t+1}
          R_t     = A_t + V_t
        """
        gamma = float(gamma)
        lam = float(lam)

        adv = np.zeros((self.n_envs,), dtype=np.float32)
        next_value = self.last_values.copy()

        for t in reversed(range(self.T)):
            not_done = 1.0 - self.dones[t].astype(np.float32)  # [n_envs]
            delta = self.rewards[t] + gamma * not_done * next_value - self.values[t]
            adv = delta + gamma * lam * not_done * adv
            self.advantages[t] = adv
            next_value = self.values[t]

        self.returns = self.advantages + self.values


# -----------------------------------------------------------------------------
# PPO update
# -----------------------------------------------------------------------------


@dataclass
class PPOConfig:
    # Sampling
    rollout_len: int = 256
    n_envs: int = 8

    # Discounting
    gamma: float = 0.99
    gae_lambda: float = 0.95

    # PPO
    clip_eps: float = 0.2
    vf_clip_eps: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: Optional[float] = 0.02

    # Optimization
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    update_epochs: int = 4
    minibatch_size: int = 256  # measured in (time, env) samples
    normalize_adv: bool = True


class PPOUpdater:
    """PPO optimizer for MAPPOPolicy."""

    def __init__(self, policy: MAPPOPolicy, cfg: PPOConfig):
        self.policy = policy
        self.cfg = cfg
        self.opt_pi, self.opt_v = policy.make_optimizers(cfg.lr_actor, cfg.lr_critic)

    def update(self, buf: RolloutBuffer) -> Dict[str, float]:
        """Run PPO update with epochs and minibatches."""
        cfg = self.cfg
        device = self.policy.device

        # Flatten time and env for critic.
        T, E, A = buf.T, buf.n_envs, buf.n_agents
        TE = T * E

        cent_flat = buf.cent_obs.reshape(TE, -1)
        ret_flat = buf.returns.reshape(TE)
        v_old_flat = buf.values.reshape(TE)

        # Actor flatten includes agent dimension.
        obs_flat = buf.obs.reshape(TE * A, buf.obs_dim)
        act_flat = buf.actions.reshape(TE * A)
        logp_old_flat = buf.logp.reshape(TE * A)

        adv_te = buf.advantages.reshape(TE)
        adv_actor = np.repeat(adv_te, A)  # [TE*A]

        if cfg.normalize_adv:
            m = float(np.mean(adv_actor))
            s = float(np.std(adv_actor))
            adv_actor = (adv_actor - m) / (s + 1e-8)

        # Convert once to torch.
        obs_flat_t = torch.as_tensor(obs_flat, dtype=torch.float32, device=device)
        act_flat_t = torch.as_tensor(act_flat, dtype=torch.int64, device=device)
        logp_old_flat_t = torch.as_tensor(logp_old_flat, dtype=torch.float32, device=device)
        adv_actor_t = torch.as_tensor(adv_actor, dtype=torch.float32, device=device)

        cent_flat_t = torch.as_tensor(cent_flat, dtype=torch.float32, device=device)
        ret_flat_t = torch.as_tensor(ret_flat, dtype=torch.float32, device=device)
        v_old_flat_t = torch.as_tensor(v_old_flat, dtype=torch.float32, device=device)

        # Indices over critic samples (time, env).
        idx_te_all = np.arange(TE, dtype=np.int64)

        # Running logs
        log = {
            "loss_total": [],
            "loss_policy": [],
            "loss_value": [],
            "entropy": [],
            "approx_kl": [],
            "clip_frac": [],
            "actor_grad_norm": [],
            "critic_grad_norm": [],
        }

        # Update epochs
        for _epoch in range(int(cfg.update_epochs)):
            np.random.shuffle(idx_te_all)

            # Minibatches are defined over (time, env) indices.
            mb = int(cfg.minibatch_size)
            if mb <= 0:
                mb = TE

            for start in range(0, TE, mb):
                mb_idx = idx_te_all[start : start + mb]
                if mb_idx.shape[0] == 0:
                    continue

                # Build actor indices: expand each (t,e) index to n_agents samples.
                base = mb_idx * A
                actor_idx = (base[:, None] + np.arange(A, dtype=np.int64)[None, :]).reshape(-1)

                mb_actor_idx_t = torch.as_tensor(actor_idx, dtype=torch.int64, device=device)
                mb_critic_idx_t = torch.as_tensor(mb_idx, dtype=torch.int64, device=device)

                # Actor batch
                obs_mb = obs_flat_t.index_select(0, mb_actor_idx_t)
                act_mb = act_flat_t.index_select(0, mb_actor_idx_t)
                logp_old_mb = logp_old_flat_t.index_select(0, mb_actor_idx_t)
                adv_mb = adv_actor_t.index_select(0, mb_actor_idx_t)

                # Critic batch
                cent_mb = cent_flat_t.index_select(0, mb_critic_idx_t)
                ret_mb = ret_flat_t.index_select(0, mb_critic_idx_t)
                v_old_mb = v_old_flat_t.index_select(0, mb_critic_idx_t)

                # Actor: PPO clipped objective
                new_logp, entropy = self.policy.evaluate_actions(obs_mb, act_mb)
                ratio = torch.exp(new_logp - logp_old_mb)

                unclipped = ratio * adv_mb
                clipped = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_mb
                loss_policy = -torch.mean(torch.minimum(unclipped, clipped))

                # Diagnostics
                approx_kl = torch.mean(logp_old_mb - new_logp).detach()
                clip_frac = torch.mean((torch.abs(ratio - 1.0) > cfg.clip_eps).float()).detach()

                # Critic: value loss with optional clipping
                v_pred = self.policy.values(cent_mb)  # [mb]
                v_delta = v_pred - v_old_mb
                v_clipped = v_old_mb + torch.clamp(v_delta, -cfg.vf_clip_eps, cfg.vf_clip_eps)
                vf_loss_unclipped = (v_pred - ret_mb) ** 2
                vf_loss_clipped = (v_clipped - ret_mb) ** 2
                loss_value = 0.5 * torch.mean(torch.maximum(vf_loss_unclipped, vf_loss_clipped))

                # Total: minimize
                loss_total = loss_policy + cfg.vf_coef * loss_value - cfg.ent_coef * entropy

                # Backprop and step
                self.opt_pi.zero_grad(set_to_none=True)
                self.opt_v.zero_grad(set_to_none=True)
                loss_total.backward()

                actor_gn = torch.nn.utils.clip_grad_norm_(self.policy.actor.parameters(), cfg.max_grad_norm)
                critic_gn = torch.nn.utils.clip_grad_norm_(self.policy.critic.parameters(), cfg.max_grad_norm)
                self.opt_pi.step()
                self.opt_v.step()

                # Log
                log["loss_total"].append(float(loss_total.detach().cpu().item()))
                log["loss_policy"].append(float(loss_policy.detach().cpu().item()))
                log["loss_value"].append(float(loss_value.detach().cpu().item()))
                log["entropy"].append(float(entropy.detach().cpu().item()))
                log["approx_kl"].append(float(approx_kl.cpu().item()))
                log["clip_frac"].append(float(clip_frac.cpu().item()))
                log["actor_grad_norm"].append(float(actor_gn.detach().cpu().item()))
                log["critic_grad_norm"].append(float(critic_gn.detach().cpu().item()))

                # Early stop if KL gets too big (helps keep PPO stable).
                if cfg.target_kl is not None:
                    if float(approx_kl.cpu().item()) > 1.5 * float(cfg.target_kl):
                        break

            if cfg.target_kl is not None:
                if len(log["approx_kl"]) > 0 and log["approx_kl"][-1] > 1.5 * float(cfg.target_kl):
                    break

        # Aggregate logs (mean)
        out = {}
        for k, v in log.items():
            out[k] = float(np.mean(v)) if len(v) else 0.0
        return out


# -----------------------------------------------------------------------------
# Rollout collection (vector env)
# -----------------------------------------------------------------------------


@torch.no_grad()
def collect_rollout_vec(
    vec_env,
    policy: MAPPOPolicy,
    reward_fn,
    rollout_len: int,
    obs_init: np.ndarray,
    *,
    gamma: float,
    lam: float,
    episode_state: Optional[Dict[str, Any]] = None,
) -> Tuple[RolloutBuffer, np.ndarray, Dict[str, float]]:
    """Collect a rollout from a vectorized env.

    Args:
      vec_env: DummyVecEnv or SubprocVecEnv
      policy: MAPPOPolicy
      reward_fn: object with __call__(env_r, info) -> (reward_n, logs)
      rollout_len: number of steps per env
      obs_init: initial obs from vec_env.reset(), shape [n_envs, n_agents, obs_dim]
      episode_state: reusable metric accumulators across rollout boundaries.
        Pass the same dict while environments continue; clear it after a reset.
        This affects logging only, never rewards or policy advantages.

    Returns:
      buf: RolloutBuffer
      obs_next: next observation after rollout (for continuing training)
      logs: dict with rollout-level logging (episode returns if available)
    """
    obs = np.asarray(obs_init, dtype=np.float32)
    n_envs, n_agents, obs_dim = obs.shape

    buf = RolloutBuffer(rollout_len=rollout_len, n_envs=n_envs, n_agents=n_agents, obs_dim=obs_dim, act_dim=policy.act_dim)

    # Keep partial episode statistics when an episode spans multiple rollouts.
    # The PPO reward buffer and common team objective are deliberately unchanged.
    state = episode_state if episode_state is not None else {}
    expected_shape = (n_envs,)
    for key in ("train", "sparse", "shaped", "deliveries", "length"):
        if key not in state:
            state[key] = np.zeros(n_envs, dtype=np.int32 if key == "length" else np.float64)
        elif np.asarray(state[key]).shape != expected_shape:
            raise ValueError("Episode metric state does not match the vector environment count")
    ep_train = state["train"]
    ep_sparse = state["sparse"]
    ep_shaped = state["shaped"]
    ep_scoring_deliveries = state["deliveries"]
    ep_len = state["length"]

    completed_train = []
    completed_sparse = []
    completed_shaped = []
    completed_deliveries = []
    completed_len = []

    # These are useful to sum shaped/sparse components.
    sum_team_train = 0.0
    sum_team_sparse = 0.0
    sum_team_shaped = 0.0

    device = policy.device

    for _t in range(int(rollout_len)):
        cent = build_central_obs(obs)  # [n_envs, cent_dim]

        # Critic value
        v = policy.values(torch.as_tensor(cent, dtype=torch.float32, device=device)).cpu().numpy().astype(np.float32)  # [n_envs]

        # Actor: flatten obs by env and agent
        obs_flat = obs.reshape(n_envs * n_agents, obs_dim)
        actions_flat_t, logp_flat_t, _entropy = policy.act(
            torch.as_tensor(obs_flat, dtype=torch.float32, device=device),
            deterministic=False,
        )
        actions_flat = actions_flat_t.cpu().numpy().astype(np.int64)
        logp_flat = logp_flat_t.cpu().numpy().astype(np.float32)

        actions = actions_flat.reshape(n_envs, n_agents)
        logp = logp_flat.reshape(n_envs, n_agents)

        # Step envs
        next_obs, env_r, done, infos = vec_env.step(actions)
        next_obs = np.asarray(next_obs, dtype=np.float32)

        # Build training rewards from reward_fn (per env)
        reward_team = np.zeros(n_envs, dtype=np.float32)
        sparse_team_step = np.zeros(n_envs, dtype=np.float32)
        for e in range(n_envs):
            r_n, rlog = reward_fn(float(env_r[e]), infos[e])
            reward_team[e] = float(np.sum(r_n))

            team_train = float(rlog.get("team_train_reward", float(np.sum(r_n))))
            team_sparse = float(rlog.get("team_sparse", float(env_r[e])))
            team_shaped = float(rlog.get("team_shaped", 0.0))

            sparse_team_step[e] = team_sparse
            ep_shaped[e] += team_shaped

            sum_team_train += team_train
            sum_team_sparse += team_sparse
            sum_team_shaped += team_shaped

        # Store
        buf.add(
            obs=obs,
            cent_obs=cent,
            actions=actions,
            logp=logp,
            reward_team=reward_team,
            done=done,
            value=v,
        )

        # Episode bookkeeping (train reward and env reward)
        ep_train += reward_team
        ep_sparse += sparse_team_step
        ep_len += 1
        for e in range(n_envs):
            if float(env_r[e]) > 0.0:
                ep_scoring_deliveries[e] += 1.0

        for e in range(n_envs):
            if bool(done[e]):
                completed_train.append(float(ep_train[e]))
                completed_sparse.append(float(ep_sparse[e]))
                completed_shaped.append(float(ep_shaped[e]))
                completed_deliveries.append(float(ep_scoring_deliveries[e]))
                completed_len.append(int(ep_len[e]))

                ep_train[e] = 0.0
                ep_sparse[e] = 0.0
                ep_shaped[e] = 0.0
                ep_scoring_deliveries[e] = 0.0
                ep_len[e] = 0

                # Let reward function reset any per-episode state, if it needs it.
                if hasattr(reward_fn, "on_episode_reset"):
                    try:
                        reward_fn.on_episode_reset(e)
                    except Exception:
                        pass

        obs = next_obs

    # Last values for bootstrapping
    last_cent = build_central_obs(obs)
    last_v = policy.values(torch.as_tensor(last_cent, dtype=torch.float32, device=device)).cpu().numpy().astype(np.float32)
    buf.finish(last_values=last_v)
    buf.compute_gae(gamma=gamma, lam=lam)

    logs = {
        "rollout_sum_team_train": float(sum_team_train),
        "rollout_sum_team_sparse": float(sum_team_sparse),
        "rollout_sum_team_shaped": float(sum_team_shaped),
        "completed_episodes": float(len(completed_train)),
        "train_ep_return_mean": float(np.mean(completed_train)) if completed_train else 0.0,
        "sparse_ep_return_mean": float(np.mean(completed_sparse)) if completed_sparse else 0.0,
        "shaped_ep_return_mean": float(np.mean(completed_shaped)) if completed_shaped else 0.0,
        "deliveries_ep_mean": float(np.mean(completed_deliveries)) if completed_deliveries else 0.0,
        "deliveries_ep_sum": float(np.sum(completed_deliveries)) if completed_deliveries else 0.0,
        "ep_len_mean": float(np.mean(completed_len)) if completed_len else 0.0,
    }

    return buf, obs, logs
