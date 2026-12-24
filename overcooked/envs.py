"""
overcooked/envs.py

Overcooked-specific environment adapter.

This file provides:
  - OvercookedMAEnv: minimal 2-agent adapter for overcooked_ai_py
  - OvercookedEnvFactory: pickle-friendly callable to build OvercookedMAEnv

Vectorized sampling wrappers (Dummy/Subproc) live in `main/mappo/envs.py`.
"""

import contextlib
import io
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np


# -----------------------------------------------------------------------------
# Optional local import helper
# -----------------------------------------------------------------------------


def _import_overcooked_modules():
    """Load the installed Overcooked-AI simulator (see requirements.txt)."""
    try:
        from overcooked_ai_py.mdp.actions import Action
        from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
        from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
    except ImportError as error:
        raise ImportError("Install the dependencies with: python -m pip install -r requirements.txt") from error
    return OvercookedGridworld, OvercookedEnv, Action


# -----------------------------------------------------------------------------
# Overcooked adapter
# -----------------------------------------------------------------------------


class OvercookedMAEnv:
    """Minimal multi-agent adapter for Overcooked-AI.

    Action convention (integer actions, shared for both agents):
      0: UP, 1: DOWN, 2: RIGHT, 3: LEFT, 4: STAY, 5: INTERACT

    Returned observation:
      np.ndarray with shape [2, obs_dim], dtype float32
    """

    def __init__(self, layout_name: str, horizon: int = 400, info_level: int = 0, suppress_output: bool = True):
        # Imports here so envs.py can be imported even when Overcooked isn't installed.
        OvercookedGridworld, OvercookedEnv, Action = _import_overcooked_modules()

        self._Action = Action
        self.layout_name = str(layout_name)
        self.horizon = int(horizon)
        self.info_level = int(info_level)
        self.suppress_output = bool(suppress_output)

        with _suppress_stdout_stderr(enabled=self.suppress_output):
            self.mdp = OvercookedGridworld.from_layout_name(self.layout_name)
            self.env = OvercookedEnv.from_mdp(self.mdp, horizon=self.horizon, info_level=self.info_level)

        self.n_agents = 2
        # Episode bookkeeping for logging (env reward only).
        self._ep_ret = 0.0
        self._ep_len = 0

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        # OvercookedEnv.reset() returns None in the official repo.
        # Some forks accept different seed kwargs; we keep it simple.
        with _suppress_stdout_stderr(enabled=self.suppress_output):
            if seed is None:
                self.env.reset()
            else:
                try:
                    self.env.reset(seed=seed)
                except TypeError:
                    # Fallback for forks that use different names or no seed.
                    self.env.reset()

        self._ep_ret = 0.0
        self._ep_len = 0

        with _suppress_stdout_stderr(enabled=self.suppress_output):
            obs_list = self.mdp.featurize_state(self.env.state, self.env.mlam)
        return np.asarray(obs_list, dtype=np.float32)

    def _infer_pot_soup_pickup_event(
        self,
        state_before,
        joint_action,
        event_infos: dict,
    ) -> list:
        """Infer soup-pickup-from-pot event (the one that gets +5 shaped reward).

        Official shaped reward grants SOUP_PICKUP_REWARD only when:
          - action is INTERACT
          - interacting tile is a pot
          - player was holding a dish
          - soup in pot was ready
        """
        n_agents = int(self.n_agents)
        flags = [False] * n_agents

        soup_pickup_any = event_infos.get("soup_pickup", [False] * n_agents)
        if not isinstance(soup_pickup_any, (list, tuple)):
            soup_pickup_any = [bool(soup_pickup_any)] * n_agents

        for agent_idx in range(n_agents):
            try:
                if agent_idx >= len(soup_pickup_any) or not bool(soup_pickup_any[agent_idx]):
                    continue
                if joint_action[agent_idx] != self._Action.INTERACT:
                    continue

                player_before = state_before.players[agent_idx]
                if not player_before.has_object():
                    continue
                held_obj = player_before.get_object()
                if held_obj is None or getattr(held_obj, "name", None) != "dish":
                    continue

                interact_pos = self._Action.move_in_direction(player_before.position, player_before.orientation)
                if self.mdp.get_terrain_type_at_pos(interact_pos) != "P":
                    continue
                if not self.mdp.soup_ready_at_location(state_before, interact_pos):
                    continue

                flags[agent_idx] = True
            except Exception:
                # Keep robust behavior across forks.
                flags[agent_idx] = False

        return flags

    def step(self, action_n: Sequence[int]) -> Tuple[np.ndarray, float, bool, dict]:
        if len(action_n) != 2:
            raise ValueError(f"OvercookedMAEnv expects 2 actions, got {len(action_n)}")

        a0 = int(action_n[0])
        a1 = int(action_n[1])
        if not (0 <= a0 <= 5 and 0 <= a1 <= 5):
            raise ValueError(f"Actions must be in [0..5], got {a0}, {a1}")

        state_before = self.env.state
        joint_action = (self._Action.INDEX_TO_ACTION[a0], self._Action.INDEX_TO_ACTION[a1])

        # Step manually (equivalent to OvercookedEnv.step) so we can retain event_infos.
        mdp_infos = None
        next_state = None
        try:
            next_state, mdp_infos = self.mdp.get_state_transition(
                self.env.state,
                joint_action,
                display_phi=False,
            )
            self.env._update_game_stats(mdp_infos)
            self.env.state = next_state
            done = bool(self.env.is_done())
            info = self.env._prepare_info_dict([{}, {}], mdp_infos)
            # Keep event signals available for custom reward reconstruction.
            event_infos = mdp_infos.get("event_infos", {})
            if not isinstance(event_infos, dict):
                event_infos = {}
            else:
                event_infos = dict(event_infos)
            event_infos["pot_soup_pickup"] = self._infer_pot_soup_pickup_event(
                state_before,
                joint_action,
                event_infos,
            )
            info["event_infos"] = event_infos
            if done:
                self.env._add_episode_info(info)
            env_r_step = float(sum(mdp_infos["sparse_reward_by_agent"]))
        except Exception:
            # Safe fallback to official API behavior if internals differ across forks.
            next_state, env_r_step, done, info = self.env.step(joint_action)
            if isinstance(info, dict):
                info = dict(info)
                info.setdefault("event_infos", {})
                info["event_infos"].setdefault("pot_soup_pickup", [False, False])

        obs_list = self.mdp.featurize_state(next_state, self.env.mlam)
        obs_n = np.asarray(obs_list, dtype=np.float32)

        # Track episode stats for env reward (useful for sanity checks).
        r = float(env_r_step)
        self._ep_ret += r
        self._ep_len += 1
        if done:
            # Keep episode summary in info for vectorized wrappers / logging.
            try:
                info = dict(info)
            except Exception:
                info = {"raw_info": info}
            episode = info.get("episode", {})
            if not isinstance(episode, dict):
                episode = {}
            episode.setdefault("r", float(self._ep_ret))
            episode.setdefault("l", int(self._ep_len))
            info["episode"] = episode

        return obs_n, r, bool(done), info

    def close(self) -> None:
        # OvercookedEnv has no mandatory close, but keep this for a consistent interface.
        return


@dataclass
class OvercookedEnvFactory:
    """Pickle-friendly callable for SubprocVecEnv."""

    layout_name: str
    horizon: int = 400
    info_level: int = 0
    suppress_output: bool = True

    def __call__(self) -> OvercookedMAEnv:
        return OvercookedMAEnv(
            layout_name=self.layout_name,
            horizon=self.horizon,
            info_level=self.info_level,
            suppress_output=self.suppress_output,
        )


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------


@contextlib.contextmanager
def _suppress_stdout_stderr(enabled: bool):
    """Suppress stdout/stderr.

    Overcooked-AI sometimes prints planner messages during initialization.
    This keeps logs clean, especially when many env workers start.
    """
    if not enabled:
        yield
        return

    old_out = sys.stdout
    old_err = sys.stderr
    try:
        sys.stdout = io.StringIO()
        sys.stderr = io.StringIO()
        yield
    finally:
        sys.stdout = old_out
        sys.stderr = old_err
