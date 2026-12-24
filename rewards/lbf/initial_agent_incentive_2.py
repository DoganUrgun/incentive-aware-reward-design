def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    before = features.get("potential_before", z)
    after = features.get("potential_after", z)
    collected = features.get("food_collected", z)
    success = features.get("success", z)
    next_potential = np.where(collected > 0, before, after)
    next_potential = np.where(success > 0, z, next_potential)
    joint_before = features.get("joint_target_distance_before", z)
    joint_after = features.get("joint_target_distance_after", z)
    joint_next = np.where(collected > 0, joint_before, joint_after)
    joint_next = np.where(success > 0, z, joint_next)
    ready_before = np.minimum(1.0, features.get("food_0_both_adjacent_before", z) + features.get("food_1_both_adjacent_before", z) + features.get("food_2_both_adjacent_before", z))
    ready_after = np.minimum(1.0, features.get("food_0_both_adjacent_after", z) + features.get("food_1_both_adjacent_after", z) + features.get("food_2_both_adjacent_after", z))
    ready_next = np.where(collected > 0, ready_before, ready_after)
    return {"distance_potential": 0.99 * next_potential - before,
            "collection": 0.15 * collected,
            "joint_approach": (0.6 / 18.0) * (joint_before - 0.99 * joint_next),
            "joint_readiness": 0.15 * (0.99 * ready_next - ready_before)}
