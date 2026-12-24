def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    nearest_before = features.get("potential_before", z)
    nearest_after = features.get("potential_after", z)
    joint_before = -features.get("joint_target_distance_before", z) / 18.0
    joint_after = -features.get("joint_target_distance_after", z) / 18.0
    success = features.get("success", z) > 0
    nearest_after = np.where(success, z, nearest_after)
    joint_after = np.where(success, z, joint_after)
    return {
        "nearest_potential": 0.35 * (0.99 * nearest_after - nearest_before),
        "joint_potential": 0.75 * (0.99 * joint_after - joint_before),
        "collection": 0.35 * features.get("task_reward", z),
    }
