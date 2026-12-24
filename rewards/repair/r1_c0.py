def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    potting = features.get("event_potting_onion", z) + features.get("event_potting_tomato", z)
    count = np.clip(features.get("faced_pot_ingredient_count_after", z), 0.0, 3.0)
    return {"recipe_progress": 2.0 * potting * count * features.get("faced_pot_can_complete_after", z),
            "useful_dish": features.get("event_useful_dish_pickup", z),
            "valid_start": 6.0 * features.get("event_valid_cooking_start", z),
            "invalid_start": -1.0 * features.get("event_invalid_cooking_start", z),
            "valid_pickup": 5.0 * features.get("event_valid_soup_pickup", z),
            "invalid_pickup": -0.5 * features.get("event_invalid_soup_pickup", z)}
