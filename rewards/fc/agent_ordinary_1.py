def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    ones = np.ones(n_agents)
    pot = features.get("event_potting_onion", z) + features.get("event_potting_tomato", z)
    dish = features.get("event_useful_dish_pickup", z)
    pickup = features.get("event_pot_soup_pickup", z)
    full = pot * features.get("faced_pot_recipe_valid_after", z)
    valid_start = features.get("event_valid_cooking_start", z)
    valid_pickup = features.get("event_valid_soup_pickup", z)
    return {"potting": 1.5 * np.sum(pot) * ones,
            "useful_dish": 1.5 * np.sum(dish) * ones,
            "soup_pickup": 2.5 * np.sum(pickup) * ones,
            "complete_recipe": 1.5 * np.sum(full) * ones,
            "valid_start": 1.5 * np.sum(valid_start) * ones,
            "valid_pickup": 1.0 * np.sum(valid_pickup) * ones}
