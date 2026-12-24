def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    ones = np.ones(n_agents)
    potting = features.get("event_potting_onion", z) + features.get("event_potting_tomato", z)
    complete = potting * features.get("faced_pot_recipe_valid_after", z)
    valid = features.get("event_valid_cooking_start", z)
    invalid = features.get("event_invalid_cooking_start", z)
    return {"potting": 1.5 * np.sum(potting) * ones,
            "useful_dish": 1.5 * np.sum(features.get("event_useful_dish_pickup", z)) * ones,
            "soup_pickup": 2.5 * np.sum(features.get("event_pot_soup_pickup", z)) * ones,
            "recipe_completion": 1.5 * np.sum(complete) * ones,
            "cooking_start": (2.0 * np.sum(valid) - 0.25 * np.sum(invalid)) * ones}
