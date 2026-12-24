def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    return {"potting": 3.0 * (features.get("event_potting_onion", z) + features.get("event_potting_tomato", z)),
            "useful_dish": 3.0 * features.get("event_useful_dish_pickup", z),
            "soup_pickup": 5.0 * features.get("event_pot_soup_pickup", z)}
