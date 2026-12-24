def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    ones = np.ones(n_agents)
    pot = features.get("event_potting_onion", z) + features.get("event_potting_tomato", z)
    dish = features.get("event_useful_dish_pickup", z)
    soup = features.get("event_pot_soup_pickup", z)
    valid_start = features.get("event_valid_cooking_start", z)
    return {"potting": 1.5 * np.sum(pot) * ones,
            "useful_dish": 1.5 * np.sum(dish) * ones,
            "soup_pickup": 2.5 * np.sum(soup) * ones,
            "valid_cooking": 2.0 * valid_start}
