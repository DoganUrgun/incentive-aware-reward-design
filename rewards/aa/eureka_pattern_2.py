def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    team = np.ones(n_agents)
    potting = features.get("event_potting_onion", z) + features.get("event_potting_tomato", z)
    dish = features.get("event_useful_dish_pickup", z)
    pickup = features.get("event_pot_soup_pickup", z)
    invalid_pickup = features.get("event_invalid_soup_pickup", z)
    valid_delivery = features.get("event_valid_delivery", z)
    return {
        "potting": 1.5 * np.sum(potting) * team,
        "useful_dish": 1.5 * np.sum(dish) * team,
        "soup_pickup": 2.5 * np.sum(pickup) * team,
        "invalid_pickup_adjustment": -1.5 * np.sum(invalid_pickup) * team,
        "valid_delivery": 1.5 * np.sum(valid_delivery) * team
    }