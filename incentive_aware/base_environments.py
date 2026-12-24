"""Instrumented adapters for Overcooked and cooperative Level-Based Foraging.

Level-based Foraging uses the unmodified PyPI lbforaging==2.0.0 simulator
(https://github.com/semitable/lb-foraging, MIT, Filippos Christianos).
Only observations, upstream rewards and diagnostic features are adapted here.
Overcooked uses this project's original adapter without changing its dynamics.
"""

from __future__ import annotations

import importlib.metadata
from typing import Optional, Sequence

import numpy as np


FEATURE_SCHEMA = {
    "potential_before": "length-2 list, negative normalized distance to task-relevant target",
    "potential_after": "length-2 list, same potential after transition; terminal potential handled by reward wrapper",
    "distance_before": "length-2 list, Manhattan distance to nearest task-relevant target",
    "distance_after": "length-2 list, corresponding post-transition distance",
    "distance_progress": "length-2 list, distance_before minus distance_after",
    "previous_distance": "alias of distance_before",
    "next_distance": "alias of distance_after",
    "progress": "alias of distance_progress",
    "blocked_move": "length-2 bool list, requested movement but position unchanged",
    "idle": "length-2 bool list, explicit upstream no-op action requested",
    "load_attempt": "LBF only: length-2 bool list, LOAD requested (does not imply success)",
    "invalid_load": "LBF only: length-2 bool list, LOAD requested without positive upstream reward",
    "successful_load": "LBF only: length-2 bool list, agent received positive upstream reward",
    "adjacent_food": "LBF only: length-2 bool list, adjacent to food after transition",
    "joint_load": "LBF only: both agents requested LOAD while adjacent to the same pre-transition food",
    "food_collected": "LBF only: number of food cells removed by upstream transition",
    "food_remaining": "LBF only: number of remaining upstream food cells",
    "success": "LBF only: all food collected; Overcooked: sparse task reward positive on this step",
}


def _actions(action_n: Sequence[int]) -> np.ndarray:
    raw = np.asarray(action_n)
    if raw.shape != (2,) or not np.isfinite(raw).all() or not np.equal(raw, np.floor(raw)).all():
        raise ValueError("Expected two finite integer actions")
    actions = raw.astype(np.int64)
    if np.any(actions < 0) or np.any(actions > 5):
        raise ValueError("Actions must lie in [0, 5]")
    return actions


def _distances(positions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    if len(targets) == 0:
        return np.zeros(len(positions), dtype=np.float32)
    return np.abs(positions[:, None, :] - targets[None, :, :]).sum(axis=-1).min(axis=-1).astype(np.float32)


class LBFCoopEnv:
    """Upstream LBF, 5x5, two level-1 agents, one level-2 food, full sight.

    Actions preserve upstream IDs: NONE=0, NORTH=1, SOUTH=2, WEST=3,
    EAST=4, LOAD=5. The task reward is the sum of upstream normalized
    agent rewards: zero except on food collection, and one for success.
    With force_coop=True the single food requires both level-1 agents.
    """

    n_agents = 2
    act_dim = 6
    action_meanings = ("NONE", "NORTH", "SOUTH", "WEST", "EAST", "LOAD")

    def __init__(self, horizon: int = 50, grid_size: int = 5, max_food: int = 1,
                 task_name: str = "lbf_coop"):
        from lbforaging.foraging import ForagingEnv

        version = importlib.metadata.version("lbforaging")
        if version != "2.0.0":
            raise RuntimeError(f"This package requires lbforaging==2.0.0; found {version}")
        self.horizon = int(horizon)
        self.grid_size = int(grid_size)
        self.max_food = int(max_food)
        if self.horizon < 1 or self.grid_size < 3 or self.max_food < 1:
            raise ValueError("horizon/food count must be positive and grid at least 3x3")
        self.task_name = str(task_name)
        self.layout_name = self.task_name
        self.env = ForagingEnv(
            players=2, min_player_level=1, max_player_level=1,
            min_food_level=2, max_food_level=2,
            field_size=(self.grid_size, self.grid_size), max_num_food=self.max_food, sight=self.grid_size,
            max_episode_steps=self.horizon, force_coop=True,
            normalize_reward=True, grid_observation=False,
            observe_agent_levels=True, penalty=0.0, render_mode=None,
        )
        self._ep_ret = 0.0
        self._ep_len = 0

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        obs, _ = self.env.reset(seed=seed)
        self._ep_ret, self._ep_len = 0.0, 0
        if np.count_nonzero(self.env.field) != self.max_food:
            raise RuntimeError("Upstream LBF failed to spawn its configured food count")
        if any(player.level != 1 for player in self.env.players) or int(self.env.field.max()) != 2:
            raise RuntimeError("Upstream LBF cooperative-level configuration was not honored")
        return np.asarray(obs, dtype=np.float32)

    def step(self, action_n: Sequence[int]):
        actions = _actions(action_n)
        before_positions = np.asarray([player.position for player in self.env.players], dtype=np.int64)
        before_food = np.argwhere(self.env.field > 0)
        before_dist = _distances(before_positions, before_food)
        # Same-food adjacency is checked before transition; an attempt is not a reward.
        joint_load = bool(np.all(actions == 5) and any(np.all(np.abs(before_positions - food).sum(axis=1) == 1) for food in before_food))
        obs, individual_rewards, terminated, truncated, upstream_info = self.env.step(actions.tolist())
        positions = np.asarray([player.position for player in self.env.players], dtype=np.int64)
        food = np.argwhere(self.env.field > 0)
        after_dist = _distances(positions, food)
        reward_by_agent = np.asarray(individual_rewards, dtype=np.float32)
        sparse_reward = float(reward_by_agent.sum())
        success = bool(len(food) == 0)
        done = bool(terminated or truncated)
        self._ep_ret += sparse_reward
        self._ep_len += 1
        features = {
            "task_name": self.task_name,
            "potential_before": (-before_dist / (2.0 * (self.grid_size - 1))).tolist(),
            "potential_after": (-after_dist / (2.0 * (self.grid_size - 1))).tolist(),
            "distance_before": before_dist.tolist(), "distance_after": after_dist.tolist(),
            "distance_progress": (before_dist - after_dist).tolist(),
            "previous_distance": before_dist.tolist(), "next_distance": after_dist.tolist(),
            "progress": (before_dist - after_dist).tolist(),
            "positions_before": before_positions.tolist(), "positions_after": positions.tolist(),
            "blocked_move": [bool(1 <= actions[i] <= 4 and np.array_equal(before_positions[i], positions[i])) for i in range(2)],
            "idle": (actions == 0).tolist(), "load_attempt": (actions == 5).tolist(),
            "invalid_load": ((actions == 5) & (reward_by_agent <= 0)).tolist(),
            "successful_load": (reward_by_agent > 0).tolist(),
            "adjacent_food": [bool(any(np.abs(pos - target).sum() == 1 for target in food)) for pos in positions],
            "joint_load": joint_load, "food_collected": int(len(before_food) - len(food)),
            "food_remaining": int(len(food)), "success": success,
        }
        info = dict(upstream_info)
        info.update({"reward_features": features, "task_name": self.task_name,
                     "sparse_r": sparse_reward, "sparse_reward_by_agent": reward_by_agent.tolist(),
                     "task_deliveries": int(len(before_food) - len(food)), "invalid_deliveries": 0,
                     "success": success, "terminated": success,
                     "truncated": bool(done and not success),
                     "event_infos": {"successful_load": (reward_by_agent > 0).tolist()}})
        if done:
            info["episode"] = {"r": self._ep_ret, "l": self._ep_len, "success": success}
        return np.asarray(obs, dtype=np.float32), sparse_reward, done, info

    def close(self) -> None:
        self.env.close()


class InstrumentedOvercookedEnv:
    """Original Overcooked dynamics with additional transition instrumentation."""

    n_agents = 2
    act_dim = 6
    action_meanings = ("UP", "DOWN", "RIGHT", "LEFT", "STAY", "INTERACT")

    def __init__(self, layout_name: str, horizon: int = 200):
        from overcooked.envs import OvercookedMAEnv

        self.layout_name = str(layout_name)
        self.task_name = str(layout_name)
        self.horizon = int(horizon)
        self.base = OvercookedMAEnv(self.layout_name, horizon=self.horizon, suppress_output=True)

    @property
    def env(self):
        return self.base.env

    @property
    def mdp(self):
        return self.base.mdp

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        return self.base.reset(seed=seed)

    def _state_features(self):
        positions = np.asarray([player.position for player in self.env.state.players], dtype=np.int64)
        distances, held = [], []
        for player in self.env.state.players:
            obj = player.get_object() if player.has_object() else None
            name = getattr(obj, "name", "none")
            held.append(name)
            # Fixed instrumentation only; policies continue to receive original observations.
            if name in ("onion", "tomato", "dish"):
                targets = self.mdp.get_pot_locations()
            elif name == "soup":
                targets = self.mdp.get_serving_locations()
            else:
                targets = self.mdp.get_onion_dispenser_locations()
            array = np.asarray(targets, dtype=np.int64).reshape(-1, 2)
            distances.append(float(_distances(np.asarray([player.position]), array)[0]))
        return positions, np.asarray(distances, dtype=np.float32), held

    def step(self, action_n: Sequence[int]):
        actions = _actions(action_n)
        before_positions, before_dist, before_held = self._state_features()
        obs, sparse_reward, done, info = self.base.step(actions)
        positions, after_dist, held = self._state_features()
        terrain = self.mdp.terrain_mtx
        diameter = float(max(1, len(terrain) + len(terrain[0]) - 2))
        info = dict(info)
        info["task_name"] = self.task_name
        info["reward_features"] = {
            "task_name": self.task_name,
            "potential_before": (-before_dist / diameter).tolist(),
            "potential_after": (-after_dist / diameter).tolist(),
            "distance_before": before_dist.tolist(), "distance_after": after_dist.tolist(),
            "distance_progress": (before_dist - after_dist).tolist(),
            "previous_distance": before_dist.tolist(), "next_distance": after_dist.tolist(),
            "progress": (before_dist - after_dist).tolist(),
            "positions_before": before_positions.tolist(), "positions_after": positions.tolist(),
            "held_object_before": before_held, "held_object_after": held,
            "blocked_move": [bool(actions[i] < 4 and np.array_equal(before_positions[i], positions[i])) for i in range(2)],
            "idle": (actions == 4).tolist(), "success": bool(sparse_reward > 0),
        }
        info["sparse_r"] = float(sparse_reward)
        info["terminated"] = False
        info["truncated"] = bool(done)
        return obs, sparse_reward, done, info

    def close(self) -> None:
        self.base.close()
