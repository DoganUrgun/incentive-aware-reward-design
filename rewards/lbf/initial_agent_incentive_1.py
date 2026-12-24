def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    before = features.get("potential_before", z)
    after = features.get("potential_after", z)
    after = np.where(features.get("success", z) > 0, z, after)
    ready = np.clip(features.get("food_0_both_adjacent_before", z) + features.get("food_1_both_adjacent_before", z) + features.get("food_2_both_adjacent_before", z), 0.0, 1.0)
    missed = ready * (features.get("action", z) != 5)
    return {"distance_potential": 0.99 * after - before,
            "missed_joint_load": -0.05 * missed,
            "collection_bonus": 0.08 * features.get("event_successful_load", z)}
