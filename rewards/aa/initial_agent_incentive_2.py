def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    ones = np.ones(n_agents)
    potting = 1.5 * np.sum(features.get("event_potting_onion", z) + features.get("event_potting_tomato", z)) * ones
    dish = 1.5 * np.sum(features.get("event_useful_dish_pickup", z)) * ones
    pickup = 2.5 * np.sum(features.get("event_pot_soup_pickup", z)) * ones
    cooking = 2.0 * features.get("event_valid_cooking_start", z) - 0.5 * features.get("event_invalid_cooking_start", z)
    return {"potting": potting, "useful_dish": dish, "soup_pickup": pickup, "cooking": cooking}
