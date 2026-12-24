"""Task semantics for fixed, scenario-local incentive interventions.

Native simulator dynamics and policy observations are unchanged. Numeric reward
features describe both sides of each transition, including required recipes and
cooperative target choice. Full native states are retained separately for replay.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib.metadata
from typing import Optional

import numpy as np

from incentive_aware.base_environments import InstrumentedOvercookedEnv as _BaseOvercooked
from incentive_aware.base_environments import LBFCoopEnv as _BaseLBF, _actions

FEATURE_SCHEMA_VERSION = "reward_semantics_1"
FEATURE_SCHEMA = {
    "state_suffixes": "State features use explicit _before/_after suffixes; event features identify the observed transition.",
    "position_x/position_y": "Per-agent native coordinates; Overcooked x/y, LBF column/row.",
    "held_soup_*": "Per-agent held-soup ingredient counts, readiness, exact required-order validity, completion feasibility and native recipe value.",
    "faced_pot_*": "Pot currently faced by each chef; pot_present distinguishes a non-pot tile. Recipe validity follows positive native required-order value, not a global three-onion rule.",
    "pot_j_*": "Fixed sorted pot slot j; team state replicated for both agents. Includes counts, idle/cooking/ready, ingredient capacity, exact-order validity and missing ingredients.",
    "event_premature_cooking_start": "An attributed native cooking start with an incomplete but extendable required recipe.",
    "event_invalid_cooking_start": "An attributed native cooking start whose ingredient multiset is not an exact positive-value required recipe.",
    "event_valid_cooking_start": "An attributed native cooking start whose ingredient multiset is an exact positive-value required recipe.",
    "food_j_*": "Fixed initial food slot j: presence, native coordinates/level, per-agent Manhattan distance and adjacency. Slots remain stable after collection; gate distance terms by active.",
    "nearest_food_id": "Nearest active fixed food slot per agent; -1 if none.",
    "partner_target_alignment": "One when both agents' nearest-food IDs agree and food remains; descriptive, not proof of optimal coordination.",
    "joint_target_id": "Active food minimizing maximum team Manhattan distance, ties by fixed slot; -1 if none.",
    "joint_target_distance": "Minimum over active foods of the maximum agent Manhattan distance to that food; zero if none.",
    "distance_to_joint_target": "Per-agent Manhattan distance to the common minimax target; zero if none.",
    "potential_before/potential_after": "Negative normalized nearest-target distance; negative per-agent scalar.",
}


def _recipe_profile(mdp, state, onions: int, tomatoes: int) -> dict:
    """Match ingredient multisets against the actual positive-value order list."""
    accepted = []
    for recipe in state.all_orders:
        value = float(mdp.get_recipe_value(state, recipe))
        if value > 0:
            ingredients = tuple(recipe.ingredients)
            accepted.append((ingredients.count("onion"), ingredients.count("tomato"), value))
    exact = [value for o, t, value in accepted if o == onions and t == tomatoes]
    possible = [(o - onions + t - tomatoes, o + t) for o, t, _ in accepted
                if o >= onions and t >= tomatoes]
    return {
        "recipe_valid": float(bool(exact)),
        "recipe_value": float(max(exact, default=0.0)),
        "can_complete": float(bool(possible)),
        "missing_ingredients": float(min((x[0] for x in possible), default=-1)),
        "target_ingredient_count": float(min((x[1] for x in possible), default=-1)),
    }


def _soup_profile(mdp, state, soup=None, recipe_cache=None) -> dict:
    ingredients = list(soup.ingredients) if soup is not None else []
    result = {
        "onion_count": float(ingredients.count("onion")),
        "tomato_count": float(ingredients.count("tomato")),
        "ingredient_count": float(len(ingredients)),
        "is_idle": float(soup is None or soup.is_idle),
        "is_cooking": float(soup is not None and soup.is_cooking),
        "is_ready": float(soup is not None and soup.is_ready),
        "cooking_tick": float(-1 if soup is None else soup._cooking_tick),
        "cook_time": float(-1 if soup is None or soup.is_idle else soup.cook_time),
    }
    key = (int(result["onion_count"]), int(result["tomato_count"]))
    if recipe_cache is None:
        recipe = _recipe_profile(mdp, state, *key)
    else:
        if key not in recipe_cache:
            recipe_cache[key] = _recipe_profile(mdp, state, *key)
        recipe = recipe_cache[key]
    result.update(recipe)
    return result


def _state_pair_features(before: dict, after: dict) -> dict:
    if set(before) != set(after):
        raise ValueError("State feature schema changed inside a transition")
    result = {}
    result.update({name + "_before": value for name, value in before.items()})
    result.update({name + "_after": value for name, value in after.items()})
    return result


def _filter_features(features, events, names):
    """Optional training IPC reduction; evaluation defaults to all evidence."""
    if names is None:
        return features, events
    kept = {name: value for name, value in features.items() if name in names or
            any(request.startswith(name + "_coordinate_") for request in names)}
    kept_events = {name: value for name, value in events.items() if "event_" + name in names}
    return kept, kept_events


def _json_state(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _json_state(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_state(item) for item in value]
    return value


class OvercookedSemanticsEnv(_BaseOvercooked):
    """Original adapter plus recipe-aware state and transition evidence."""

    def __init__(self, layout_name, horizon=200, record_states=True, feature_names=None):
        super().__init__(layout_name, horizon=horizon)
        self.record_states = bool(record_states)
        self.feature_names = None if feature_names is None else frozenset(feature_names)

    def _numeric_state(self, state):
        from overcooked_ai_py.mdp.overcooked_mdp import Recipe
        recipe_cache = {}  # Local to this exact snapshot/order list; never stale after replay.
        positions = [player.position for player in state.players]
        result = {"position_x": [p[0] for p in positions], "position_y": [p[1] for p in positions],
                  "orientation_x": [p.orientation[0] for p in state.players],
                  "orientation_y": [p.orientation[1] for p in state.players],
                  "timestep": float(state.timestep), "horizon": float(self.horizon),
                  "time_remaining": float(max(0, self.horizon - state.timestep)),
                  "ingredient_capacity": float(Recipe.MAX_NUM_INGREDIENTS),
                  "required_order_count": float(len(state.all_orders))}
        held_names = [p.get_object().name if p.has_object() else "none" for p in state.players]
        for name in ("none", "onion", "tomato", "dish", "soup"):
            result["held_" + name] = [float(h == name) for h in held_names]
        held = [_soup_profile(self.mdp, state, p.get_object() if p.has_object() and p.get_object().name == "soup" else None, recipe_cache)
                for p in state.players]
        for name in ("onion_count", "tomato_count", "ingredient_count", "is_ready", "recipe_valid", "recipe_value"):
            result["held_soup_" + name] = [profile[name] if held_names[i] == "soup" else 0.0 for i, profile in enumerate(held)]
        facing = [tuple(np.asarray(p.position) + np.asarray(p.orientation)) for p in state.players]
        pots = sorted(self.mdp.get_pot_locations())
        pot_profiles = {}
        for j, pos in enumerate(pots):
            soup = state.get_object(pos) if state.has_object(pos) else None
            profile = _soup_profile(self.mdp, state, soup, recipe_cache)
            profile.update({"x": float(pos[0]), "y": float(pos[1]), "occupied": float(soup is not None)})
            pot_profiles[pos] = profile
            for name in ("is_ready", "is_cooking", "recipe_valid", "onion_count", "tomato_count"):
                result[f"pot_{j}_{name}"] = profile[name]
            result[f"pot_{j}_distance"] = [float(abs(x - pos[0]) + abs(y - pos[1])) for x, y in positions]
        exemplar = next(iter(pot_profiles.values())) if pot_profiles else _soup_profile(self.mdp, state, recipe_cache=recipe_cache)
        empty_profile = {name: 0.0 for name in exemplar}
        for name in ("onion_count", "tomato_count", "ingredient_count", "is_idle", "is_cooking", "is_ready",
                     "recipe_valid", "recipe_value", "can_complete", "missing_ingredients", "cooking_tick"):
            result["faced_pot_" + name] = [pot_profiles.get(pos, empty_profile)[name] for pos in facing]
        result["faced_pot_present"] = [float(pos in pot_profiles) for pos in facing]
        for symbol, terrain in (("pot", "P"), ("serving", "S"), ("onion", "O"), ("tomato", "T"), ("dish", "D"), ("counter", "X")):
            result["facing_" + symbol] = [float(self.mdp.get_terrain_type_at_pos(pos) == terrain) for pos in facing]
        result["pot_count"] = float(len(pots))
        result["ready_pot_count"] = float(sum(p["is_ready"] for p in pot_profiles.values()))
        result["cooking_pot_count"] = float(sum(p["is_cooking"] for p in pot_profiles.values()))
        result["valid_ready_pot_count"] = float(sum(p["is_ready"] * p["recipe_valid"] for p in pot_profiles.values()))
        result["invalid_started_pot_count"] = float(sum((1 - p["is_idle"]) * (1 - p["recipe_valid"]) for p in pot_profiles.values()))
        return result

    def step(self, action_n):
        actions = _actions(action_n)
        state_before = self.env.state  # Native transition constructs a new state.
        before = self._numeric_state(state_before)
        raw_before = _json_state(state_before.to_dict()) if self.record_states else None
        obs, task_reward, done, info = super().step(actions)
        state_after = self.env.state
        after = self._numeric_state(state_after)
        events = dict(info.get("event_infos", {}))
        started = np.zeros(2, dtype=bool)
        premature, invalid, valid = started.copy(), started.copy(), started.copy()
        claimed_pots = set()
        for i, player in enumerate(state_before.players):
            pos = tuple(np.asarray(player.position) + np.asarray(player.orientation))
            if actions[i] != 5 or player.has_object() or pos in claimed_pots or pos not in self.mdp.get_pot_locations():
                continue
            old = state_before.get_object(pos) if state_before.has_object(pos) else None
            new = state_after.get_object(pos) if state_after.has_object(pos) else None
            if new is not None and (old is None or old.is_idle) and not new.is_idle:
                started[i] = True
                claimed_pots.add(pos)
                profile = _soup_profile(self.mdp, state_after, new)
                valid[i] = bool(profile["recipe_valid"])
                invalid[i] = not valid[i]
                premature[i] = invalid[i] and bool(profile["can_complete"]) and profile["missing_ingredients"] > 0
        events.update(cooking_start=started.tolist(), premature_cooking_start=premature.tolist(),
                      invalid_cooking_start=invalid.tolist(), valid_cooking_start=valid.tolist())
        pickup = np.asarray(events.get("pot_soup_pickup", [False, False]), dtype=bool)
        delivery = np.asarray(events.get("soup_delivery", [False, False]), dtype=bool)
        sparse = np.asarray(info.get("sparse_r_by_agent", [task_reward / 2] * 2), dtype=np.float64)
        held_valid = np.asarray(after["held_soup_recipe_valid"], dtype=bool)
        events.update(valid_soup_pickup=(pickup & held_valid).tolist(), invalid_soup_pickup=(pickup & ~held_valid).tolist(),
                      valid_delivery=(delivery & (sparse > 0)).tolist(), invalid_delivery=(delivery & (sparse <= 0)).tolist())
        features = dict(info["reward_features"])
        features.update(_state_pair_features(before, after))
        features["action"] = actions.tolist()
        features, events = _filter_features(features, events, self.feature_names)
        info.update(event_infos=events, reward_features=features, sparse_reward_by_agent=sparse.tolist(),
                    feature_schema_version=FEATURE_SCHEMA_VERSION,
                    terminated=bool(self.mdp.is_terminal(state_after)),
                    truncated=bool(done and not self.mdp.is_terminal(state_after)))
        if self.record_states:
            info.update(reward_state_before=raw_before, reward_state_after=_json_state(state_after.to_dict()))
        return obs, task_reward, done, info


class LBFSemanticsEnv(_BaseLBF):
    """Unmodified LBF with fixed food identities and partner-target evidence."""

    def __init__(self, horizon=50, grid_size=10, max_food=3, task_name="lbf_10x10_3food",
                 sight=None, player_level=1, food_level=2, record_states=True, feature_names=None):
        from lbforaging.foraging import ForagingEnv
        if importlib.metadata.version("lbforaging") != "2.0.0":
            raise RuntimeError("The study pins lbforaging==2.0.0")
        self.horizon, self.grid_size, self.max_food = int(horizon), int(grid_size), int(max_food)
        self.player_level, self.food_level = int(player_level), int(food_level)
        self.sight = self.grid_size if sight is None else int(sight)
        self.record_states = bool(record_states)
        self.feature_names = None if feature_names is None else frozenset(feature_names)
        if min(self.horizon, self.max_food, self.player_level, self.sight) < 1 or self.grid_size < 4:
            raise ValueError("Positive horizon/count/levels/sight and grid_size>=4 required")
        if not self.player_level < self.food_level <= 2 * self.player_level:
            raise ValueError("Food must require and permit both configured players")
        self.task_name = self.layout_name = str(task_name)
        self.env = ForagingEnv(players=2, min_player_level=self.player_level, max_player_level=self.player_level,
            min_food_level=self.food_level, max_food_level=self.food_level,
            field_size=(self.grid_size, self.grid_size), max_num_food=self.max_food, sight=self.sight,
            max_episode_steps=self.horizon, force_coop=True, normalize_reward=True,
            grid_observation=False, observe_agent_levels=True, penalty=0.0, render_mode=None)
        self._ep_ret, self._ep_len = 0.0, 0
        self._food_slots = []

    def reset(self, seed=None):
        obs, _ = self.env.reset(seed=seed)
        self._ep_ret, self._ep_len = 0.0, 0
        self._food_slots = [tuple(p) for p in np.argwhere(self.env.field > 0)]
        if len(self._food_slots) != self.max_food:
            raise RuntimeError("Upstream LBF failed to place the configured food count")
        if any(p.level != self.player_level for p in self.env.players) or int(self.env.field.max()) != self.food_level:
            raise RuntimeError("Upstream LBF cooperative level configuration was not honored")
        return np.asarray(obs, dtype=np.float32)

    def _snapshot(self):
        return {"field": self.env.field.tolist(), "players": [{"position": [int(v) for v in p.position], "level": int(p.level)} for p in self.env.players],
                "food_slots": [[int(v) for v in p] for p in self._food_slots], "timestep": int(self.env.current_step)}

    def _numeric_state(self):
        positions = np.asarray([p.position for p in self.env.players])
        result = {"position_x": positions[:, 1].tolist(), "position_y": positions[:, 0].tolist(),
                  "player_level": [p.level for p in self.env.players],
                  "timestep": float(self.env.current_step), "horizon": float(self.horizon),
                  "time_remaining": float(max(0, self.horizon - self.env.current_step)),
                  "partner_distance": float(np.abs(positions[0] - positions[1]).sum())}
        active, distances = [], []
        for j, pos in enumerate(self._food_slots):
            level = int(self.env.field[pos])
            distance = np.abs(positions - np.asarray(pos)).sum(axis=1)
            active.append(level > 0)
            distances.append(distance)
            result.update({f"food_{j}_active": float(level > 0), f"food_{j}_level": float(level),
                           f"food_{j}_x": float(pos[1]), f"food_{j}_y": float(pos[0]),
                           f"food_{j}_distance": distance.tolist(),
                           f"food_{j}_adjacent": ((distance == 1) & (level > 0)).astype(float).tolist(),
                           f"food_{j}_both_adjacent": float(bool(level > 0 and np.all(distance == 1)))})
        masked = np.where(np.asarray(active)[:, None], np.asarray(distances), np.inf)
        if any(active):
            nearest = masked.argmin(axis=0)
            target = int(masked.max(axis=1).argmin())
            joint_distance = np.asarray(distances[target], dtype=float)
            result.update(nearest_food_id=nearest.tolist(), partner_target_alignment=float(nearest[0] == nearest[1]),
                target_disagreement=float(nearest[0] != nearest[1]),
                joint_target_id=float(target), joint_target_distance=float(joint_distance.max()),
                distance_to_joint_target=joint_distance.tolist(),
                joint_target_cost=float(joint_distance.sum()),
                partner_ready_at_joint_target=(joint_distance[::-1] == 1).astype(float).tolist(),
                nearest_food_distance=masked.min(axis=0).tolist())
        else:
            result.update(nearest_food_id=[-1, -1], partner_target_alignment=0.0, target_disagreement=0.0, joint_target_id=-1.0,
                joint_target_distance=0.0, distance_to_joint_target=[0.0, 0.0], joint_target_cost=0.0,
                partner_ready_at_joint_target=[0.0, 0.0], nearest_food_distance=[0.0, 0.0])
        result["active_food_count"] = float(sum(active))
        return result

    def step(self, action_n):
        actions = _actions(action_n)
        before = self._numeric_state()
        raw_before = self._snapshot() if self.record_states else None
        obs, reward, done, info = super().step(actions)
        after = self._numeric_state()
        features = dict(info["reward_features"])
        features.update(_state_pair_features(before, after))
        features.update(action=actions.tolist(), joint_target_progress=float(before["joint_target_distance"] - after["joint_target_distance"]),
                        nearest_food_progress=(np.asarray(before["nearest_food_distance"]) - np.asarray(after["nearest_food_distance"])).tolist())
        features, events = _filter_features(features, info.get("event_infos", {}), self.feature_names)
        info.update(reward_features=features, event_infos=events, feature_schema_version=FEATURE_SCHEMA_VERSION)
        if self.record_states:
            info.update(reward_state_before=raw_before, reward_state_after=self._snapshot())
        return obs, reward, done, info


LBF_PRESETS = {"lbf_coop": (5, 1), "lbf_coop_2food": (8, 2),
               "lbf_10x10_3food": (10, 3), "lbf_12x12_3food": (12, 3)}


def make_environment(task_name: str, horizon: Optional[int] = None, **task_options):
    generic = {key: task_options.pop(key) for key in ("record_states", "feature_names") if key in task_options}
    if task_name.startswith("lbf"):
        if task_name not in LBF_PRESETS:
            raise ValueError(f"Unknown LBF preset: {task_name}")
        unknown = set(task_options) - {"grid_size", "max_food", "sight", "player_level", "food_level"}
        if unknown:
            raise ValueError(f"Unknown LBF options: {sorted(unknown)}")
        grid, food = LBF_PRESETS[task_name]
        options = {"grid_size": grid, "max_food": food, **task_options}
        return LBFSemanticsEnv(horizon=50 if horizon is None else horizon, task_name=task_name, **options, **generic)
    if task_options:
        raise ValueError("Overcooked does not accept LBF task options")
    return OvercookedSemanticsEnv(task_name, horizon=200 if horizon is None else horizon, **generic)


@dataclass(frozen=True)
class EnvFactory:
    task_name: str
    horizon: Optional[int] = None
    options: Optional[dict] = None

    def __call__(self):
        return make_environment(self.task_name, self.horizon, **dict(self.options or {}))
