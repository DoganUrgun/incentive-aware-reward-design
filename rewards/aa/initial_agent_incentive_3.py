def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    ones = np.ones(n_agents)
    pot = features.get("event_potting_onion", z) + features.get("event_potting_tomato", z)
    dish = features.get("event_useful_dish_pickup", z)
    pickup = features.get("event_pot_soup_pickup", z)
    invalid_pickup = features.get("event_invalid_soup_pickup", z)
    valid_start = features.get("event_valid_cooking_start", z)
    invalid_start = features.get("event_invalid_cooking_start", z)
    return {"potting": 1.25 * np.sum(pot) * ones + 0.5 * pot,
            "useful_dish": 1.5 * np.sum(dish) * ones,
            "soup_pickup": (2.5 * np.sum(pickup) - 0.25 * np.sum(invalid_pickup)) * ones,
            "cook_quality": 1.5 * valid_start - 0.5 * invalid_start}
