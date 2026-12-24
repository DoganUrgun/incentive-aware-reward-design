def candidate_shaping(features, n_agents):
    """Reward both players for approaching and collecting a common food."""
    z = np.zeros(n_agents)
    current_target = features.get("joint_target_id_before", z)
    next_target = features.get("joint_target_id_after", z)
    collected = features.get("food_collected", z)
    successful_load = features.get("successful_load", z)

    # Compare progress only while both states refer to the same active food.
    # A collection can change the target, so give collection credit by itself.
    comparable = (current_target >= 0) * (current_target == next_target) * (collected == 0)
    joint_progress = features.get("joint_target_progress", z)
    return {"progress_to_shared_food": comparable * joint_progress / 18.0,
            "successful_joint_load": successful_load / 6.0}
