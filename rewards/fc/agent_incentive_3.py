def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    ones = np.ones(n_agents)
    pot = features.get("event_potting_onion", z) + features.get("event_potting_tomato", z)
    dish = features.get("event_useful_dish_pickup", z)
    valid_pickup = features.get("event_valid_soup_pickup", z)
    invalid_pickup = features.get("event_invalid_soup_pickup", z)
    valid_start = features.get("event_valid_cooking_start", z)
    delivery = features.get("event_valid_delivery", z)
    complete_pot = pot * features.get("faced_pot_recipe_valid_after", z)
    build_pot = pot * np.clip(features.get("faced_pot_ingredient_count_before", z), 0.0, 1.0)
    return {"potting": 1.5 * np.sum(pot) * ones,
            "build_pot": 1.0 * np.sum(build_pot) * ones,
            "complete_pot": 1.0 * np.sum(complete_pot) * ones,
            "useful_dish": 1.5 * np.sum(dish) * ones,
            "soup_pickup": (3.0 * np.sum(valid_pickup) + 1.5 * np.sum(invalid_pickup)) * ones,
            "valid_start": 2.5 * np.sum(valid_start) * ones,
            "delivery": 3.0 * delivery + 1.0 * np.sum(delivery) * ones}
