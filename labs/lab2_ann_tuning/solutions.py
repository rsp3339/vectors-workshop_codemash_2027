# ABOUTME: Worked solutions for Lab 2's TASK cells, one function per TASK.
# ABOUTME: build_notebooks.py splices each body into lab2_solution.ipynb; names like `recall_at_k` are lab globals.

import numpy as np


def my_recall_at_k(approx_ids: np.ndarray, truth_ids: np.ndarray, k: int) -> float:
    per_query = [len(set(approx[:k].tolist()) & set(truth[:k].tolist())) / k
                 for approx, truth in zip(approx_ids, truth_ids)]
    return float(np.mean(per_query))


def sweep_ef(index, queries, truth, ef_values, k=10):
    rows = []
    for ef in ef_values:
        index.ef = ef
        ids = index.search(queries, k).ids
        recall = recall_at_k(ids, truth, k)  # noqa: F821
        t = time_queries(lambda q: index.search(q[None, :], k), list(queries))  # noqa: F821
        rows.append({"ef": ef, "recall": recall, "median_ms": t.median_ms, "qps": t.qps})
    return rows
