# ABOUTME: Worked solutions for Lab 4's TASK cells, one function per TASK.
# ABOUTME: build_notebooks.py splices each body into lab4_solution.ipynb.

import numpy as np


def my_ndcg_at_k(ranked, relevant, k):
    dcg = sum((2 ** relevant.get(doc, 0) - 1) / np.log2(rank + 1)
              for rank, doc in enumerate(ranked[:k], start=1))
    # The ideal ranking puts the highest grades first, using the judgements alone.
    ideal = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / np.log2(rank + 1) for rank, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def classify(first_rel_rank, k=K, top_k_context=TOP_K_CONTEXT):  # noqa: F821
    if first_rel_rank is None:
        return "context missing"
    if first_rel_rank > k:
        return "context noise"
    if first_rel_rank > top_k_context:
        return "context overflow"
    return "retrieval succeeded"
