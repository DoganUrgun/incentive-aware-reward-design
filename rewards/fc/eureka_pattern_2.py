def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    team = np.ones(n_agents)

    viable = features.get("event_viable_onion_potting", z) + features.get("event_viable_tomato_potting", z)
    dish = features.get("event_useful_dish_pickup", z)
    valid_start = features.get("event_valid_cooking_start", z)
    invalid_start = features.get("event_invalid_cooking_start", z)
    pickup = features.get("event_pot_soup_pickup", z)
    valid_pickup = features.get("event_valid_soup_pickup", z)
    delivery = features.get("event_valid_delivery", z)

    before = 0.8 * features.get("held_soup_recipe_valid_before", z) * (1.0 - np.minimum(features.get("distance_before", z), 8.0) / 8.0)
    after = 0.8 * features.get("held_soup_recipe_valid_after", z) * (1.0 - np.minimum(features.get("distance_after", z), 8.0) / 8.0)
    after = np.where(features.get("time_remaining_after", z) > 0.0, after, z)

    return {
        "viable_potting": 1.5 * np.sum(viable) * team,
        "useful_dish": 1.5 * np.sum(dish) * team,
        "cooking_start": np.sum(1.5 * valid_start - 1.0 * invalid_start) * team,
        "soup_pickup": np.sum(1.0 * pickup + 1.5 * valid_pickup) * team,
        "valid_delivery": 2.0 * np.sum(delivery) * team,
        "soup_progress": np.sum(0.99 * after - before) * team
    }
