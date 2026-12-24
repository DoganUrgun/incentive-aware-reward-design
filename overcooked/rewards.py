"""Read native task and shaping rewards reported by Overcooked-AI."""
from typing import Any, Dict, Tuple
import numpy as np


def parse_overcooked_reward_components(
    env_step_reward: float,
    info: Dict[str, Any],
    n_agents: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract sparse and env-shaped reward vectors from `info` in a robust way."""

    sparse_by_agent = None
    if isinstance(info, dict):
        for key in ("sparse_r_by_agent", "sparse_reward_by_agent", "reward_sparse_by_agent"):
            if key not in info:
                continue
            try:
                arr = np.asarray(info[key], dtype=np.float32).reshape(-1)
                if arr.size == 1:
                    arr = np.full(n_agents, float(arr.item()), dtype=np.float32)
                if arr.size == n_agents:
                    sparse_by_agent = arr.astype(np.float32, copy=False)
                    break
            except Exception:
                continue
    if sparse_by_agent is None:
        sparse_by_agent = np.full(n_agents, float(env_step_reward) / float(n_agents), dtype=np.float32)

    shaped_by_agent = None
    if isinstance(info, dict):
        for key in ("shaped_r_by_agent", "shaped_reward_by_agent", "reward_shaped_by_agent"):
            if key not in info:
                continue
            try:
                arr = np.asarray(info[key], dtype=np.float32).reshape(-1)
                if arr.size == 1:
                    arr = np.full(n_agents, float(arr.item()), dtype=np.float32)
                if arr.size == n_agents:
                    shaped_by_agent = arr.astype(np.float32, copy=False)
                    break
            except Exception:
                continue
    if shaped_by_agent is None:
        shaped_by_agent = np.zeros(n_agents, dtype=np.float32)

    return sparse_by_agent, shaped_by_agent
