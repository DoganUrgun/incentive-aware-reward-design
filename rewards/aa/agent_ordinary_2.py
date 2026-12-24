def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    ones = np.ones(n_agents)
    potting = features.get("event_potting_onion", z) + features.get("event_potting_tomato", z)
    viable = features.get("event_viable_onion_potting", z) + features.get("event_viable_tomato_potting", z)
    count = features.get("faced_pot_ingredient_count_before", z)
    return {"potting": 1.5 * np.sum(potting) * ones,
            "useful_dish": 1.5 * np.sum(features.get("event_useful_dish_pickup", z)) * ones,
            "soup_pickup": 2.5 * np.sum(features.get("event_pot_soup_pickup", z)) * ones,
            "fill_progress": 0.75 * np.sum(viable * count) * ones,
            "valid_start": 2.0 * np.sum(features.get("event_valid_cooking_start", z)) * ones}
