def candidate_shaping(features, n_agents):
    z = np.zeros(n_agents)
    before = features.get("potential_before", z)
    after = features.get("potential_after", z)
    after = np.where(features.get("success", z) > 0, z, after)
    return {"distance_potential": 0.99 * after - before}
