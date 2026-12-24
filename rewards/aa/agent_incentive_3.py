def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    ones = np.ones(n_agents)
    pot = features.get("event_viable_onion_potting", z) + features.get("event_viable_tomato_potting", z)
    dish = features.get("event_useful_dish_pickup", z)
    valid = features.get("event_valid_soup_pickup", z)
    invalid = features.get("event_invalid_soup_pickup", z)
    start = features.get("event_valid_cooking_start", z)
    bad_start = features.get("event_invalid_cooking_start", z)
    return {"potting": 0.75 * np.sum(pot) * ones + 1.5 * pot,
            "useful_dish": 0.75 * np.sum(dish) * ones + 1.5 * dish,
            "valid_pickup": 1.25 * np.sum(valid) * ones + 2.5 * valid,
            "clearance": 0.5 * np.sum(invalid) * ones + 1.0 * invalid,
            "cooking_start": 0.5 * np.sum(start) * ones + 1.0 * start - 0.5 * np.sum(bad_start) * ones - 1.0 * bad_start}
