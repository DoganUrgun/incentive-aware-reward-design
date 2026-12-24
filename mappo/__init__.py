"""
main/mappo

Environment-agnostic MAPPO core + generic vectorized environment wrappers.

We keep these utilities separate from any specific environment (Overcooked, etc.)
so we can reuse MAPPO across future environments.
"""

from .mappo import MAPPOPolicy, PPOConfig, PPOUpdater, collect_rollout_vec, get_device, set_seed
