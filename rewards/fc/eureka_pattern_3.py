def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    team = np.ones(n_agents)
    potting = features.get("event_potting_onion", z) + features.get("event_potting_tomato", z)
    dish = features.get("event_useful_dish_pickup", z)
    pickup = features.get("event_pot_soup_pickup", z)
    valid_pickup = features.get("event_valid_soup_pickup", z)
    valid_start = features.get("event_valid_cooking_start", z)
    invalid_start = features.get("event_invalid_cooking_start", z)
    delivery = features.get("event_valid_delivery", z)
    return {
        "potting": 1.5 * np.sum(potting) * team,
        "useful_dish": 1.5 * np.sum(dish) * team,
        "soup_pickup": np.sum(2.0 * pickup + 1.0 * valid_pickup) * team,
        "cooking_start": np.sum(0.75 * valid_start - 0.3 * invalid_start) * team,
        "valid_delivery": 1.0 * np.sum(delivery) * team
    }