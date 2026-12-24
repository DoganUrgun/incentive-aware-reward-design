def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    ones = np.ones(n_agents)
    placed = features.get("event_potting_onion", z) + features.get("event_potting_tomato", z)
    potting = 1.5 * np.sum(placed) * ones
    dish = 1.5 * np.sum(features.get("event_useful_dish_pickup", z)) * ones
    pickup = 2.5 * np.sum(features.get("event_pot_soup_pickup", z)) * ones
    completion = 3.0 * placed * features.get("faced_pot_recipe_valid_after", z)
    start = 3.0 * features.get("event_valid_cooking_start", z)
    return {"potting": potting, "useful_dish": dish, "soup_pickup": pickup, "recipe_completion": completion, "valid_start": start}
