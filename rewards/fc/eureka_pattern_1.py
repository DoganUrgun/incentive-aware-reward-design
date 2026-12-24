def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    team = np.ones(n_agents)
    potting = features.get("event_potting_onion", z) + features.get("event_potting_tomato", z)
    dish = features.get("event_useful_dish_pickup", z)
    pickup = features.get("event_pot_soup_pickup", z)
    valid_pickup = features.get("event_valid_soup_pickup", z)
    valid_start = features.get("event_valid_cooking_start", z)
    valid_delivery = features.get("event_valid_delivery", z)
    return {
        "potting": 1.5 * np.sum(potting) * team,
        "useful_dish": 1.5 * np.sum(dish) * team,
        "soup_pickup": (2.0 * np.sum(pickup) + 1.0 * np.sum(valid_pickup)) * team,
        "valid_start": 1.0 * np.sum(valid_start) * team,
        "valid_delivery": 2.0 * np.sum(valid_delivery) * team
    }
