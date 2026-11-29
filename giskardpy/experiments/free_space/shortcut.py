"""Shortens a path without getting closer to obstacles than allowed."""
from __future__ import annotations
import numpy as np


def resample(path, step=0.03):
    out = [path[0]]
    for a, b in zip(path, path[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out += [a + (b - a) * i / n for i in range(1, n + 1)]
    return np.array(out)


def shortcut(path, boxes, clearance, attempts=600):
    """Connects random points of the path by straight lines wherever that is free."""
    rng = np.random.default_rng(0)

    def is_free(a, b):
        samples = np.linspace(a, b, max(2, int(np.linalg.norm(b - a) / 0.01) + 1))
        return min(box.signed_distance(samples).min() for box in boxes) >= clearance - 1e-6

    path = resample(np.asarray(path, float))
    for _ in range(attempts):
        if len(path) < 3:
            break
        i, j = np.sort(rng.integers(0, len(path), 2))
        if j - i < 2 or not is_free(path[i], path[j]):
            continue
        path = np.concatenate([path[:i], resample(path[[i, j]]), path[j + 1:]])
    return path
