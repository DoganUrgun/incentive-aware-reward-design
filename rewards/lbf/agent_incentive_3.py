def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    before = features.get("potential_before", z)
    after = features.get("potential_after", z)
    collected = features.get("food_collected", z)
    after = np.where(features.get("success", z) > 0, z, after)
    distance = np.where(collected > 0, z, 0.99 * after - before)
    return {"distance_potential": distance, "collection_bonus": 0.2 * collected}
