"""The same field, with a compiled distance computation."""
from __future__ import annotations
import time
from dataclasses import dataclass

import numba
import numpy as np
from geodesic_field import GeodesicField, ObstacleBox


@numba.njit(cache=True, nogil=True, fastmath=True)
def grid_signed_distance(lower, shape, spacing, rotations, translations, halves):
    out = np.empty(shape)
    for i in range(shape[0]):
        x = lower[0] + spacing * i
        for j in range(shape[1]):
            y = lower[1] + spacing * j
            for k in range(shape[2]):
                z = lower[2] + spacing * k
                best = 1e9
                for b in range(len(halves)):
                    R, t = rotations[b], translations[b]
                    dx, dy, dz = x - t[0], y - t[1], z - t[2]
                    outside, inside = 0.0, -1e9
                    for a in range(3):
                        q = abs(R[0, a] * dx + R[1, a] * dy + R[2, a] * dz) - halves[b, a]
                        if q > 0:
                            outside += q * q
                        inside = max(inside, q)
                    best = min(best, np.sqrt(outside) if inside > 0 else inside)
                out[i, j, k] = best
    return out


@dataclass(kw_only=True)
class FastGeodesicField(GeodesicField):
    def __post_init__(self):
        shape = np.ceil((self.upper - self.lower) / self.spacing).astype(int) + 1
        start = time.perf_counter()
        self.sdf = grid_signed_distance(
            np.asarray(self.lower, float), (int(shape[0]), int(shape[1]), int(shape[2])), self.spacing,
            np.array([b.root_T_box[:3, :3] for b in self.boxes]),
            np.array([b.root_T_box[:3, 3] for b in self.boxes]),
            np.array([b.size / 2 for b in self.boxes]))
        axes = [self.lower[a] + self.spacing * np.arange(shape[a]) for a in range(3)]
        points = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
        self.sdf_time = time.perf_counter() - start
        self.free = self.sdf > self.hard_clearance
        start = time.perf_counter()
        self._solve(points)
        self.solve_time = time.perf_counter() - start
