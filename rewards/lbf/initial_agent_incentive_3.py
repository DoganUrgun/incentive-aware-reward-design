def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    before = features.get("potential_before", z)
    after = features.get("potential_after", z)
    collected = features.get("food_collected", z)
    after = np.where(collected > 0, before, after)
    joint_before = features.get("joint_target_distance_before", z)
    joint_after = features.get("joint_target_distance_after", z)
    joint_progress = np.where(collected > 0, z, joint_before - joint_after)
    loads = features.get("successful_load", z)
    final_food = features.get("active_food_count_before", z) == 1
    return {"distance_potential": 0.60 * (0.99 * after - before),
            "joint_progress": 0.04 * joint_progress,
            "collection": 0.20 * loads,
            "completion": 0.20 * loads * final_food}
