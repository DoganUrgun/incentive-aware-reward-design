def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    collected = features.get("food_collected", z)

    nearest_before = features.get("potential_before", z)
    nearest_after = features.get("potential_after", z)
    nearest = 0.45 * (0.99 * nearest_after - nearest_before)
    nearest = np.where(collected > 0, z, nearest)

    b0 = np.maximum(features.get("food_0_distance_before", z) - 1.0, 0.0)
    b1 = np.maximum(features.get("food_1_distance_before", z) - 1.0, 0.0)
    b2 = np.maximum(features.get("food_2_distance_before", z) - 1.0, 0.0)
    a0 = np.maximum(features.get("food_0_distance_after", z) - 1.0, 0.0)
    a1 = np.maximum(features.get("food_1_distance_after", z) - 1.0, 0.0)
    a2 = np.maximum(features.get("food_2_distance_after", z) - 1.0, 0.0)

    cb0 = np.where(features.get("food_0_active_before", z) > 0, 0.35 * np.max(b0) + 0.65 * np.mean(b0), 100.0)
    cb1 = np.where(features.get("food_1_active_before", z) > 0, 0.35 * np.max(b1) + 0.65 * np.mean(b1), 100.0)
    cb2 = np.where(features.get("food_2_active_before", z) > 0, 0.35 * np.max(b2) + 0.65 * np.mean(b2), 100.0)
    ca0 = np.where(features.get("food_0_active_after", z) > 0, 0.35 * np.max(a0) + 0.65 * np.mean(a0), 100.0)
    ca1 = np.where(features.get("food_1_active_after", z) > 0, 0.35 * np.max(a1) + 0.65 * np.mean(a1), 100.0)
    ca2 = np.where(features.get("food_2_active_after", z) > 0, 0.35 * np.max(a2) + 0.65 * np.mean(a2), 100.0)
    cost_before = np.minimum(cb0, np.minimum(cb1, cb2))
    cost_after = np.minimum(ca0, np.minimum(ca1, ca2))
    cost_before = np.where(cost_before < 100.0, cost_before, z)
    cost_after = np.where(cost_after < 100.0, cost_after, z)
    together = 0.08 * (cost_before - 0.99 * cost_after)
    together = np.where(collected > 0, z, together)

    return {"nearest_progress": nearest,
            "cooperative_progress": together,
            "food_completion": 0.08 * collected}
