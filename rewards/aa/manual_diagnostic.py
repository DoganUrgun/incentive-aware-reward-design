def candidate_shaping(features, n_agents):
    """Use the existing manual reward and the diagnostic's recipe rules."""
    z = np.zeros(n_agents)
    team = np.ones(n_agents)

    potting = features.get("event_potting_onion", z) + features.get("event_potting_tomato", z)
    compatible = features.get("faced_pot_can_complete_after", z) > 0
    dish = features.get("event_useful_dish_pickup", z)
    pickup = features.get("event_pot_soup_pickup", z)
    valid_pickup = features.get("event_valid_soup_pickup", z)
    valid_start = features.get("event_valid_cooking_start", z)
    invalid_start = features.get("event_invalid_cooking_start", z)

    # Keep dish and pot-clearance credit from the standard manual reward.
    # Reward the chef who starts a valid recipe or collects a valid soup.
    return {"viable_ingredient_placement": 1.5 * np.sum(potting * compatible) * team,
            "useful_dish_pickup": 1.5 * np.sum(dish) * team,
            "soup_pickup_and_clearance": 2.5 * np.sum(pickup) * team,
            "recipe_start": valid_start - invalid_start,
            "valid_soup_pickup": valid_pickup}
