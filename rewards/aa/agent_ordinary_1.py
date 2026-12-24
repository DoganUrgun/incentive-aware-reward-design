def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    ones = np.ones(n_agents)
    potting = features.get("event_potting_onion", z) + features.get("event_potting_tomato", z)
    dish = features.get("event_useful_dish_pickup", z)
    pickup = features.get("event_pot_soup_pickup", z)
    valid_start = features.get("event_valid_cooking_start", z)
    invalid_start = features.get("event_invalid_cooking_start", z)
    complete = potting * features.get("faced_pot_recipe_valid_after", z)
    return {"potting": 1.5 * np.sum(potting) * ones,
            "useful_dish": 1.5 * np.sum(dish) * ones,
            "soup_pickup": 2.5 * np.sum(pickup) * ones,
            "recipe_start": 2.0 * valid_start - 0.5 * invalid_start,
            "recipe_completion": 2.0 * complete}
