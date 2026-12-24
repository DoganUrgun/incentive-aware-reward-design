def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    before = features.get("potential_before", z)
    after = features.get("potential_after", z)
    after = np.where(features.get("success", z) > 0, z, after)
    distance = 0.99 * after - before
    switched = (features.get("food_collected", z) > 0) & (features.get("success", z) <= 0)
    distance = np.where(switched, z, distance)
    ready = np.maximum(features.get("food_0_both_adjacent_before", z), features.get("food_1_both_adjacent_before", z))
    ready = np.maximum(ready, features.get("food_2_both_adjacent_before", z))
    missed_load = -0.03 * ready * (features.get("action", z) != 5)
    return {"distance_potential": distance, "missed_load": missed_load}
