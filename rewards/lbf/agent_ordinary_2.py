def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    before = features.get("potential_before", z)
    after = features.get("potential_after", z)
    after = np.where(features.get("success", z) > 0, z, after)
    joint_before = -features.get("distance_to_joint_target_before", z) / 18.0
    joint_after = -features.get("distance_to_joint_target_after", z) / 18.0
    joint_after = np.where(features.get("success", z) > 0, z, joint_after)
    return {"nearest_potential": 0.99 * after - before,
            "joint_potential": 0.65 * (0.99 * joint_after - joint_before),
            "collection": 0.4 * features.get("event_successful_load", z)}
