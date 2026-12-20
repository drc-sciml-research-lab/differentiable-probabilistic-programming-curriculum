# 2. Identifiability & Mimicry Audit (`identifiability_and_mimicry_audit`)

The 6-regime blind synthetic audit withholds *all* ground-truth labels and tests whether the combined `M9+M10+M11` pipeline separates:
1. Persistent Gaussian fGn (`H = 0.80, alpha = 2.0`).
2. Memoryless heavy-tail mimic (`alpha = 1.35, d = 0`).
3. Persistent heavy-tail LFSM (`H = 0.84, alpha = 1.40, d > 0`).
4. Trended Gaussian fGn (`H = 0.75 + linear drift`).
5. Subsampled critical branching (`sigma = 0.95, p_obs = 0.05`, rescued by Wilting–Priesemann MR).
6. Subcritical branching control (`sigma = 0.50`).
