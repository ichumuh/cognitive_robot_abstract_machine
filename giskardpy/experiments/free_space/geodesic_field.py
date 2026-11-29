"""
Prototype: a cost-to-go field over the free space around boxes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numba
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates


# %% obstacles


@dataclass(kw_only=True)
class ObstacleBox:
    """An oriented box given by its pose in the world root and its full edge lengths."""

    root_T_box: np.ndarray
    size: np.ndarray

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        rotation, translation = self.root_T_box[:3, :3], self.root_T_box[:3, 3]
        local = (points - translation) @ rotation
        q = np.abs(local) - self.size / 2
        return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)


def boxes_of_world(world, robot_bodies) -> list[ObstacleBox]:
    from semantic_digital_twin.world_description.geometry import Box

    boxes = []
    for body in world.bodies_with_collision:
        if body in robot_bodies:
            continue
        for shape in body.collision.shapes:
            if not isinstance(shape, Box):
                raise TypeError(f"prototype only knows boxes, got {type(shape)}")
            root_T_shape = world.transform(shape.origin, world.root).to_np()
            boxes.append(
                ObstacleBox(
                    root_T_box=root_T_shape,
                    size=np.array([shape.scale.x, shape.scale.y, shape.scale.z], float),
                )
            )
    return boxes


# %% eikonal solver


@numba.njit(cache=True)
def _update(u, slowness_h, i, j, k):
    nx, ny, nz = u.shape
    inf = np.inf
    a = min(u[i - 1, j, k] if i > 0 else inf, u[i + 1, j, k] if i < nx - 1 else inf)
    b = min(u[i, j - 1, k] if j > 0 else inf, u[i, j + 1, k] if j < ny - 1 else inf)
    c = min(u[i, j, k - 1] if k > 0 else inf, u[i, j, k + 1] if k < nz - 1 else inf)
    if a > b:
        a, b = b, a
    if b > c:
        b, c = c, b
    if a > b:
        a, b = b, a
    if a == inf:
        return inf
    f = slowness_h
    x = a + f
    if x > b:
        x = 0.5 * (a + b + np.sqrt(max(2 * f * f - (a - b) ** 2, 0.0)))
        if x > c:
            s = a + b + c
            d = s * s - 3 * (a * a + b * b + c * c - f * f)
            x = (s + np.sqrt(max(d, 0.0))) / 3
    return x


@numba.njit(cache=True)
def fast_sweep(u, frozen, slowness, h, tolerance, maximum_rounds):
    """Godunov fast sweeping; returns the number of rounds of eight sweeps it took."""
    nx, ny, nz = u.shape
    for round_index in range(maximum_rounds):
        change = 0.0
        for sweep in range(8):
            for ii in range(nx):
                i = ii if sweep & 1 else nx - 1 - ii
                for jj in range(ny):
                    j = jj if sweep & 2 else ny - 1 - jj
                    for kk in range(nz):
                        k = kk if sweep & 4 else nz - 1 - kk
                        if frozen[i, j, k]:
                            continue
                        new = _update(u, slowness[i, j, k] * h, i, j, k)
                        old = u[i, j, k]
                        if new < old:
                            if old == np.inf:
                                change = np.inf
                            else:
                                change = max(change, old - new)
                            u[i, j, k] = new
        if change < tolerance:
            return round_index + 1
    return -1


@numba.njit(cache=True)
def upwind_gradient(u, h):
    """Gradient built from the same upwind neighbours the solver used."""
    nx, ny, nz = u.shape
    g = np.zeros((nx, ny, nz, 3))
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                v = u[i, j, k]
                if v == np.inf:
                    continue
                for axis in range(3):
                    di, dj, dk = int(axis == 0), int(axis == 1), int(axis == 2)
                    n = (nx, ny, nz)[axis]
                    index = (i, j, k)[axis]
                    lo = u[i - di, j - dj, k - dk] if index > 0 else np.inf
                    hi = u[i + di, j + dj, k + dk] if index < n - 1 else np.inf
                    if lo <= hi and lo < v:
                        g[i, j, k, axis] = (v - lo) / h
                    elif hi < v:
                        g[i, j, k, axis] = (hi - v) / h
    return g


# %% field


@dataclass(kw_only=True)
class GeodesicField:
    """Cost-to-go to :attr:`goal` for a point keeping its distance from obstacles."""

    boxes: list[ObstacleBox]
    lower: np.ndarray
    upper: np.ndarray
    goal: np.ndarray
    spacing: float = 0.02
    hard_clearance: float = 0.1
    """Points closer to an obstacle than this are not free."""
    soft_clearance: float = 0.2
    """Points closer than this cost more."""
    minimum_speed: float = 0.2

    solve_time: float = field(default=0.0, init=False)
    sdf_time: float = field(default=0.0, init=False)

    def __post_init__(self):
        shape = np.ceil((self.upper - self.lower) / self.spacing).astype(int) + 1
        axes = [self.lower[a] + self.spacing * np.arange(shape[a]) for a in range(3)]
        start = time.perf_counter()
        points = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
        self.sdf = np.min([b.signed_distance(points) for b in self.boxes], axis=0)
        self.sdf_time = time.perf_counter() - start
        self.free = self.sdf > self.hard_clearance
        start = time.perf_counter()
        self._solve(points)
        self.solve_time = time.perf_counter() - start

    def _solve(self, points):
        if self.signed_distance(self.goal) <= self.hard_clearance:
            raise ValueError(
                f"goal clearance {self.signed_distance(self.goal):.3f} is below "
                f"{self.hard_clearance}"
            )
        ramp = (self.sdf - self.hard_clearance) / (
            self.soft_clearance - self.hard_clearance
        )
        speed = np.clip(ramp, self.minimum_speed, 1.0)
        u = np.full(self.sdf.shape, np.inf)
        seed = np.linalg.norm(points - self.goal, axis=-1) <= 2 * self.spacing
        seed &= self.free
        u[seed] = np.linalg.norm(points[seed] - self.goal, axis=-1) / speed[seed]
        self.rounds = fast_sweep(
            u, seed | ~self.free, 1.0 / speed, self.spacing, 1e-6, 100
        )
        if self.rounds < 0:
            raise RuntimeError("fast sweeping did not converge")
        self.u = u
        self.gradient = upwind_gradient(u, self.spacing)
        self.reachable = np.isfinite(u)
        self.nearest_reachable = distance_transform_edt(
            ~self.reachable, return_distances=False, return_indices=True
        )

    def _grid_coordinates(self, x):
        return (np.asarray(x) - self.lower) / self.spacing

    def signed_distance(self, x) -> float:
        return float(min(b.signed_distance(np.asarray(x)[None])[0] for b in self.boxes))

    def straight_line_is_free(self, x) -> bool:
        n = max(2, int(np.linalg.norm(self.goal - x) / (self.spacing / 2)) + 1)
        samples = np.linspace(x, self.goal, n)
        distances = np.min([b.signed_distance(samples) for b in self.boxes], axis=0)
        return bool(np.all(distances > self.hard_clearance))

    def lookup(self, x) -> tuple[np.ndarray, float]:
        """:return: The unit direction to move in from `x` and the cost to go."""
        x = np.asarray(x, float)
        if self.straight_line_is_free(x):
            error = self.goal - x
            distance = np.linalg.norm(error)
            return error / max(distance, 1e-9), float(distance)
        c = np.clip(self._grid_coordinates(x), 0, np.array(self.u.shape) - 1.000001)
        base = np.floor(c).astype(int)
        t = c - base
        direction, value, total = np.zeros(3), 0.0, 0.0
        for corner in np.ndindex(2, 2, 2):
            index = tuple(base + corner)
            if not self.reachable[index]:
                continue
            w = float(np.prod(np.where(corner, t, 1 - t)))
            g = self.gradient[index]
            norm = np.linalg.norm(g)
            if norm > 0:
                direction -= w * g / norm
            value += w * self.u[index]
            total += w
        if total < 1e-6 or np.linalg.norm(direction) < 1e-6:
            # outside of the free space: leave it by the shortest way
            nearest = self.nearest_reachable[(slice(None), *np.round(c).astype(int))]
            error = self.lower + self.spacing * nearest - x
            distance = np.linalg.norm(error)
            return error / max(distance, 1e-9), float(distance + self.u[tuple(nearest)])
        return direction / np.linalg.norm(direction), value / total

    def trace(self, x, step=0.01, maximum_steps=5000) -> np.ndarray | None:
        """:return: The path of following the field from `x`, None if it gets stuck."""
        path = [np.asarray(x, float)]
        for _ in range(maximum_steps):
            remaining = np.linalg.norm(self.goal - path[-1])
            if remaining <= step:
                return np.array(path + [self.goal])
            direction, _ = self.lookup(path[-1])
            path.append(path[-1] + step * direction)
        return None
