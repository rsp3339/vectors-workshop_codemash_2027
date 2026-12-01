# ABOUTME: Worked solutions for Lab 1's TASK cells, one function per TASK.
# ABOUTME: build_notebooks.py splices each body into lab1_solution.ipynb; names like `normalize` are lab globals.

import numpy as np


def my_normalize(x):
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    # An all-zero row has norm 0; dividing it by 1 instead leaves it as zeros.
    return x / np.where(norms == 0, 1.0, norms)


def truncate(vectors, dim):
    kept = vectors[:, :dim]
    # Dropping dimensions leaves each vector shorter than 1, so restore unit length.
    return normalize(kept)  # noqa: F821
