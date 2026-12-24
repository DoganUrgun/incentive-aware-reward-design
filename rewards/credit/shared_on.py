def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    potting = (features.get("event_potting_onion", z) + features.get("event_potting_tomato", z)) * features.get("faced_pot_can_complete_after", z)
    demand = np.minimum(1.0, features.get("pot_0_recipe_valid_after", z) + features.get("pot_1_recipe_valid_after", z))
    cook_role = np.array([1.0, 0.0])
    return {"potting": 3.0 * potting,
            "supply_credit": 1.5 * np.sum(potting) * np.ones(n_agents),
            "useful_dish": 3.0 * features.get("event_useful_dish_pickup", z),
            "early_cook_dish_cost": -0.01 * cook_role * features.get("held_dish_after", z) * (1.0 - demand),
            "valid_start": 4.0 * features.get("event_valid_cooking_start", z),
            "invalid_start": -0.5 * features.get("event_invalid_cooking_start", z),
            "valid_pickup": 5.0 * features.get("event_valid_soup_pickup", z),
            "invalid_pickup": -0.02 * features.get("event_invalid_soup_pickup", z),
            "supply_completion": 1.5 * np.sum(features.get("event_valid_soup_pickup", z)) * np.array([0.0, 1.0])}
