def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    potting = (features.get('event_potting_onion', z) + features.get('event_potting_tomato', z)) * features.get('faced_pot_can_complete_after', z)
    demand = np.minimum(1.0, features.get('pot_0_recipe_valid_after', z) + features.get('pot_1_recipe_valid_after', z))
    cook_role = np.array([1.0, 0.0])
    splitCredit0Term0 = np.asarray(3.0 * potting, dtype=np.float64) + np.zeros(n_agents)
    splitCredit0Term1 = np.asarray(1.5 * np.sum(potting) * np.ones(n_agents), dtype=np.float64) + np.zeros(n_agents)
    splitCredit0Term2 = np.asarray(3.0 * features.get('event_useful_dish_pickup', z), dtype=np.float64) + np.zeros(n_agents)
    splitCredit0Term3 = np.asarray(-0.01 * cook_role * features.get('held_dish_after', z) * (1.0 - demand), dtype=np.float64) + np.zeros(n_agents)
    splitCredit0Term4 = np.asarray(4.0 * features.get('event_valid_cooking_start', z), dtype=np.float64) + np.zeros(n_agents)
    splitCredit0Term5 = np.asarray(-0.5 * features.get('event_invalid_cooking_start', z), dtype=np.float64) + np.zeros(n_agents)
    splitCredit0Term6 = np.asarray(5.0 * features.get('event_valid_soup_pickup', z), dtype=np.float64) + np.zeros(n_agents)
    splitCredit0Term7 = np.asarray(-0.02 * features.get('event_invalid_soup_pickup', z), dtype=np.float64) + np.zeros(n_agents)
    splitCredit0Term8 = np.asarray(1.5 * np.sum(features.get('event_valid_soup_pickup', z)) * np.array([0.0, 1.0]), dtype=np.float64) + np.zeros(n_agents)
    splitCredit0Raw = np.zeros(2) + splitCredit0Term0 + splitCredit0Term1 + splitCredit0Term2 + splitCredit0Term3 + splitCredit0Term4 + splitCredit0Term5 + splitCredit0Term6 + splitCredit0Term7 + splitCredit0Term8
    splitCredit0Base = np.clip(splitCredit0Raw, -8.0, 8.0)
    splitCredit0Delta = 6.0 * potting - splitCredit0Term0 - splitCredit0Term1
    splitCredit0Delta = splitCredit0Delta - 0.5 * np.sum(splitCredit0Delta)
    splitCredit0Room = np.where(splitCredit0Delta >= 0.0, 8.0 - splitCredit0Base, 8.0 + splitCredit0Base)
    splitCredit0Kappa = np.clip(np.minimum(1.0, np.min(splitCredit0Room / np.maximum(np.abs(splitCredit0Delta), 1e-12))), 0.0, 1.0)
    return {'potting': splitCredit0Term0, 'supply_credit': splitCredit0Term1, 'useful_dish': splitCredit0Term2, 'early_cook_dish_cost': splitCredit0Term3, 'valid_start': splitCredit0Term4, 'invalid_start': splitCredit0Term5, 'valid_pickup': splitCredit0Term6, 'invalid_pickup': splitCredit0Term7, 'supply_completion': splitCredit0Term8, 'preserved_clipping': splitCredit0Base - splitCredit0Raw, 'credit_reallocation': splitCredit0Kappa * splitCredit0Delta}
