def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    ones = np.ones(n_agents)
    pot = features.get("event_potting_onion", z) + features.get("event_potting_tomato", z)
    dish = features.get("event_useful_dish_pickup", z)
    pickup = features.get("event_pot_soup_pickup", z)
    valid_start = features.get("event_valid_cooking_start", z)
    invalid_start = features.get("event_invalid_cooking_start", z)
    valid_delivery = features.get("event_valid_delivery", z)
    count = np.clip(features.get("faced_pot_ingredient_count_before", z), 0.0, 2.0)
    return {"potting": 1.5 * np.sum(pot) * ones,
            "later_potting": 0.75 * np.sum(pot * count) * ones,
            "useful_dish": 1.5 * np.sum(dish) * ones,
            "soup_pickup": 2.5 * np.sum(pickup) * ones,
            "valid_start": 2.0 * np.sum(valid_start) * ones,
            "invalid_start": -0.5 * invalid_start,
            "delivery": 4.0 * np.sum(valid_delivery) * ones}
