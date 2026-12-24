def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    ones = np.ones(n_agents)
    pot = features.get("event_potting_onion", z) + features.get("event_potting_tomato", z)
    complete = pot * features.get("faced_pot_recipe_valid_after", z) * (1.0 - features.get("faced_pot_recipe_valid_before", z))
    dish = features.get("event_useful_dish_pickup", z)
    pickup = features.get("event_pot_soup_pickup", z)
    good = features.get("event_valid_cooking_start", z)
    bad = features.get("event_invalid_cooking_start", z)
    return {"potting": 0.75 * np.sum(pot) * ones + 1.5 * pot,
            "completion": 0.375 * np.sum(complete) * ones + 0.75 * complete,
            "useful_dish": 0.75 * np.sum(dish) * ones + 1.5 * dish,
            "soup_pickup": 1.25 * np.sum(pickup) * ones + 2.5 * pickup,
            "recipe_start": 0.5 * np.sum(good - bad) * ones + 2.0 * (good - bad)}
