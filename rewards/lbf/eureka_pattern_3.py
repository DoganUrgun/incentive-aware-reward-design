def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    collected = features.get("food_collected", z)

    near_before = features.get("potential_before", z)
    near_after = features.get("potential_after", z)
    near_after = np.where(collected > 0, near_before, near_after)
    nearest = 0.6 * (0.99 * near_after - near_before)

    d0b = np.maximum(features.get("food_0_distance_before", z) - 1.0, 0.0)
    d1b = np.maximum(features.get("food_1_distance_before", z) - 1.0, 0.0)
    d2b = np.maximum(features.get("food_2_distance_before", z) - 1.0, 0.0)
    d0a = np.maximum(features.get("food_0_distance_after", z) - 1.0, 0.0)
    d1a = np.maximum(features.get("food_1_distance_after", z) - 1.0, 0.0)
    d2a = np.maximum(features.get("food_2_distance_after", z) - 1.0, 0.0)

    c0b = np.where(features.get("food_0_active_before", z) > 0, np.max(d0b) + 0.5 * np.sum(d0b), 100.0)
    c1b = np.where(features.get("food_1_active_before", z) > 0, np.max(d1b) + 0.5 * np.sum(d1b), 100.0)
    c2b = np.where(features.get("food_2_active_before", z) > 0, np.max(d2b) + 0.5 * np.sum(d2b), 100.0)
    c0a = np.where(features.get("food_0_active_after", z) > 0, np.max(d0a) + 0.5 * np.sum(d0a), 100.0)
    c1a = np.where(features.get("food_1_active_after", z) > 0, np.max(d1a) + 0.5 * np.sum(d1a), 100.0)
    c2a = np.where(features.get("food_2_active_after", z) > 0, np.max(d2a) + 0.5 * np.sum(d2a), 100.0)

    cost_before = np.minimum(c0b, np.minimum(c1b, c2b))
    cost_after = np.minimum(c0a, np.minimum(c1a, c2a))
    cost_before = np.where(features.get("active_food_count_before", z) > 0, cost_before, z)
    cost_after = np.where(features.get("active_food_count_after", z) > 0, cost_after, z)
    joint_before = -0.025 * cost_before
    joint_after = -0.025 * cost_after
    joint_after = np.where(collected > 0, joint_before, joint_after)
    coordination = 0.99 * joint_after - joint_before

    ready_before = np.maximum(features.get("food_0_both_adjacent_before", z), np.maximum(features.get("food_1_both_adjacent_before", z), features.get("food_2_both_adjacent_before", z)))
    ready_after = np.maximum(features.get("food_0_both_adjacent_after", z), np.maximum(features.get("food_1_both_adjacent_after", z), features.get("food_2_both_adjacent_after", z)))
    ready_after = np.where(collected > 0, ready_before, ready_after)
    readiness = 0.08 * (0.99 * ready_after - ready_before)

    return {"nearest": nearest, "coordination": coordination, "readiness": readiness, "collection": 0.04 * collected}
