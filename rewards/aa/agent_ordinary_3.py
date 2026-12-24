def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    ones = np.ones(n_agents)
    potting = features.get("event_potting_onion", z) + features.get("event_potting_tomato", z)
    dish = features.get("event_useful_dish_pickup", z)
    pickup = features.get("event_pot_soup_pickup", z)
    valid_start = features.get("event_valid_cooking_start", z)
    valid_pickup = features.get("event_valid_soup_pickup", z)
    return {"potting": 0.75 * np.sum(potting) * ones + 1.5 * potting,
            "useful_dish": 0.75 * np.sum(dish) * ones + 1.5 * dish,
            "soup_pickup": 0.875 * np.sum(pickup) * ones + 1.75 * pickup,
            "valid_cooking": 0.75 * np.sum(valid_start) * ones + 1.5 * valid_start,
            "valid_pickup": 0.875 * np.sum(valid_pickup) * ones + 1.75 * valid_pickup}
