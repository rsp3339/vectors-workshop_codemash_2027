# ABOUTME: Worked solutions for Lab 3's TASK cells, one function per TASK.
# ABOUTME: build_notebooks.py splices each body into lab3_solution.ipynb.

import numpy as np


def my_linear_blend(results, weights, top_k=None):
    scores = {}
    for (ids, raw), weight in zip(results, weights):
        for doc, s in zip(np.asarray(ids).tolist(), np.asarray(raw).tolist()):
            scores[doc] = scores.get(doc, 0.0) + weight * s
    # Best first; ties go to the lower doc id so the order is reproducible.
    ranked = sorted(scores, key=lambda d: (-scores[d], d))
    return ranked[:top_k] if top_k else ranked


def my_rrf(results, k_const=60, top_k=None):
    scores = {}
    for ids, _ in results:  # the scores are ignored: only the rank counts
        for rank, doc in enumerate(np.asarray(ids).tolist(), start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k_const + rank)
    ranked = sorted(scores, key=lambda d: (-scores[d], d))
    return ranked[:top_k] if top_k else ranked
