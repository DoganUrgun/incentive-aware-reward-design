def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    ones = np.ones(n_agents)
    pot = features.get("event_potting_onion", z) + features.get("event_potting_tomato", z)
    dish = features.get("event_useful_dish_pickup", z)
    pickup = features.get("event_pot_soup_pickup", z)
    complete = pot * features.get("faced_pot_recipe_valid_after", z)
    second = pot * (features.get("faced_pot_ingredient_count_before", z) == 1) * features.get("faced_pot_can_complete_after", z)
    valid_start = features.get("event_valid_cooking_start", z)
    valid_pickup = features.get("event_valid_soup_pickup", z)
    return {"potting": 1.5 * np.sum(pot) * ones,
            "useful_dish": 1.5 * np.sum(dish) * ones,
            "soup_pickup": 2.5 * np.sum(pickup) * ones,
            "complete_recipe": 2.0 * np.sum(complete) * ones,
            "second_ingredient": 1.0 * second,
            "valid_start": 4.0 * valid_start,
            "valid_pickup": 0.5 * np.sum(valid_pickup) * ones}
