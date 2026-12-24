def candidate_shaping(features, n_agents):
    """Hand-written recipe-aware progress with shared contributor credit."""
    z = np.zeros(n_agents)
    potting = features.get("event_potting_onion", z) + features.get("event_potting_tomato", z)
    compatible_potting = potting * (features.get("faced_pot_can_complete_after", z) > 0) * (features.get("faced_pot_is_idle_after", z) > 0)
    valid_cooking = features.get("event_valid_cooking_start", z)
    valid_pickup = features.get("event_valid_soup_pickup", z)
    progress = 0.5 * compatible_potting + valid_cooking + valid_pickup
    shared = 0.5 * np.sum(progress) / n_agents * np.ones(n_agents)
    invalid = features.get("event_invalid_cooking_start", z) + features.get("event_invalid_soup_pickup", z) + features.get("event_invalid_delivery", z)
    return {"own_valid_progress": 0.5 * progress,
            "shared_valid_progress": shared,
            "invalid_recipe_events": -1.0 * invalid}
