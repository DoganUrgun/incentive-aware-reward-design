def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    ones = np.ones(n_agents)
    return {"potting": 1.5 * np.sum(features.get("event_potting_onion", z) + features.get("event_potting_tomato", z)) * ones,
            "useful_dish": 1.5 * np.sum(features.get("event_useful_dish_pickup", z)) * ones,
            "soup_pickup": 2.5 * np.sum(features.get("event_pot_soup_pickup", z)) * ones}
