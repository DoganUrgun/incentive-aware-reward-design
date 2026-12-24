def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    ones = np.ones(n_agents)
    pot = features.get("event_potting_onion", z) + features.get("event_potting_tomato", z)
    complete = pot * features.get("faced_pot_recipe_valid_after", z)
    dish = features.get("event_useful_dish_pickup", z)
    valid_pickup = features.get("event_valid_soup_pickup", z)
    invalid_pickup = features.get("event_invalid_soup_pickup", z)
    valid_start = features.get("event_valid_cooking_start", z)
    invalid_start = features.get("event_invalid_cooking_start", z)
    active0 = features.get("pot_0_is_cooking_before", z) * features.get("pot_0_recipe_valid_before", z)
    active1 = features.get("pot_1_is_cooking_before", z) * features.get("pot_1_recipe_valid_before", z)
    cooking = np.minimum(1.0, active0 + active1)
    viable = features.get("event_viable_onion_potting", z) + features.get("event_viable_tomato_potting", z)
    first = viable * (features.get("faced_pot_ingredient_count_before", z) == 0.0)
    parallel = cooking * (first + features.get("event_valid_soup_pickup", z))
    extra = 0.25 * parallel + 0.125 * np.sum(parallel) * ones
    return {"overlap": extra, "potting": 0.75 * np.sum(pot) * ones + 1.5 * pot,
            "recipe_complete": 0.5 * np.sum(complete) * ones + 1.0 * complete,
            "useful_dish": 0.75 * np.sum(dish) * ones + 1.5 * dish,
            "valid_soup_pickup": 1.25 * np.sum(valid_pickup) * ones + 2.5 * valid_pickup,
            "invalid_clearance": 1.25 * np.sum(invalid_pickup) * ones + 2.5 * invalid_pickup,
            "valid_start": 0.5 * np.sum(valid_start) * ones + valid_start,
            "invalid_start": -0.5 * np.sum(invalid_start) * ones - 1.0 * invalid_start}
