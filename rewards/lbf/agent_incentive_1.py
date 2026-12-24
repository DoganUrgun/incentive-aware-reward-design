def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    before = features.get("potential_before", z)
    after = features.get("potential_after", z)
    collected = features.get("food_collected", z)
    joint_before = features.get("joint_target_distance_before", z)
    joint_after = features.get("joint_target_distance_after", z)
    nearest = np.where(collected > 0, z, 0.5 * (0.99 * after - before))
    coordination = np.where(collected > 0, z, 0.25 * (joint_before - 0.99 * joint_after) / 18.0)
    completion = 0.1 * collected
    return {"nearest": nearest, "coordination": coordination, "completion": completion}
