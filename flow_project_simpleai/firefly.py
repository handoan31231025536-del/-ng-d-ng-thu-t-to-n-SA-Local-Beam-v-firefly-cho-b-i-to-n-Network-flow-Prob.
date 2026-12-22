"""
firefly.py  --  FIREFLY ALGORITHM (the seminar algorithm)

A swarm of fireflies. Each firefly has a POSITION: one decimal in [0,1] per
candidate path (the fraction of that path's bottleneck to use). Decoding the
position gives a whole-number plan (alloc), whose fitness decides how BRIGHT
the firefly is (more flow with no overload = brighter).

Every firefly flies toward every brighter firefly:

    new = old + attraction * (brighter - old) + alpha * random_nudge
    attraction = beta0 * e^(-gamma * distance^2)

  beta0  : attraction when two fireflies are at the same spot
  gamma  : how fast attraction fades with distance (big = only follow close ones)
  alpha  : size of the random nudge; it shrinks every round (like SA cooling)

The brightest firefly has nobody to follow, so it only wanders a little.
"""
import math
import time

import numpy as np

from problem import FlowProblem


def firefly(net, n_fire=30, iters=250, alpha=0.6, beta0=1.0, gamma=0.3,
            alpha_decay=0.98, K=40, seed=None):
    start = time.perf_counter()
    problem = FlowProblem(net, K)
    rng = np.random.default_rng(seed)
    P = problem.P

    # ---- 1. random swarm ------------------------------------------------
    pos = rng.random((n_fire, P)) ** 2
    plans = [problem.decode(x) for x in pos]
    scores = np.array([problem.fitness(a) for a in plans], dtype=float)

    i = int(np.argmin(scores))
    best, best_score = plans[i].copy(), float(scores[i])
    history = [-best_score]          # flow minus penalty (bigger = better)

    # ---- 2. main loop ---------------------------------------------------
    for _ in range(iters):
        order = np.argsort(scores)                  # brightest first
        new_pos, new_scores = pos.copy(), scores.copy()

        for i in range(n_fire):
            has_brighter = False
            for j in order:
                if scores[j] < scores[i]:           # j is brighter than i
                    # distance^2 (scaled by P so gamma means the same for any P)
                    dist2 = float(np.mean((pos[i] - pos[j]) ** 2)) * P
                    attraction = beta0 * math.exp(-gamma * dist2)
                    new_pos[i] += (attraction * (pos[j] - new_pos[i])
                                   + alpha * (rng.random(P) - 0.5))
                    has_brighter = True
            if not has_brighter:                    # the brightest: wander a little
                new_pos[i] += alpha * 0.3 * (rng.random(P) - 0.5)

            new_pos[i] = np.clip(new_pos[i], 0.0, 1.0)     # stay inside [0,1]
            plan = problem.decode(new_pos[i])
            new_scores[i] = problem.fitness(plan)
            plans[i] = plan
            if new_scores[i] < best_score:
                best, best_score = plan.copy(), float(new_scores[i])

        pos, scores = new_pos, new_scores
        alpha *= alpha_decay                         # less randomness over time
        history.append(-best_score)

    return problem.to_result("Firefly", best, start, history,
                             extra=f"n={n_fire}, beta0={beta0}, gamma={gamma}, paths={P}")
