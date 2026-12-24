def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    team = np.ones(n_agents)

    potting = features.get("event_potting_onion", z) + features.get("event_potting_tomato", z)
    viable = features.get("event_viable_onion_potting", z) + features.get("event_viable_tomato_potting", z)
    dish = features.get("event_useful_dish_pickup", z)
    pickup = features.get("event_pot_soup_pickup", z)
    valid_pickup = features.get("event_valid_soup_pickup", z)
    valid_start = features.get("event_valid_cooking_start", z)
    invalid_start = features.get("event_invalid_cooking_start", z)

    before = -0.1 * features.get("held_soup_recipe_valid_before", z) * np.clip(features.get("distance_before", z), 0.0, 10.0)
    after = -0.1 * features.get("held_soup_recipe_valid_after", z) * np.clip(features.get("distance_after", z), 0.0, 10.0)
    after = np.where(features.get("time_remaining_after", z) > 0.0, after, z)

    return {
        "potting": (np.sum(potting) + 0.5 * np.sum(viable)) * team,
        "useful_dish": 1.5 * np.sum(dish) * team,
        "soup_pickup": (np.sum(pickup) + 1.5 * np.sum(valid_pickup)) * team,
        "cooking_start": (0.5 * np.sum(valid_start) - 0.75 * np.sum(invalid_start)) * team,
        "delivery_potential": np.sum(0.99 * after - before) * team
    }