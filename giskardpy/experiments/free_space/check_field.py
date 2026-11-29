import time
import numpy as np
from geodesic_field import GeodesicField, ObstacleBox

def box(x, y, z, sx, sy, sz):
    T = np.eye(4); T[:3, 3] = x, y, z
    return ObstacleBox(root_T_box=T, size=np.array([sx, sy, sz], float))

low, up = np.array([-1., -1., -.5]), np.array([1., 1., .5])
far = [box(50, 0, 0, 1, 1, 1)]
warm = GeodesicField(boxes=far, lower=low, upper=up, goal=np.array([.6, 0, 0.]), spacing=.1)
for h in (.04, .02, .01):
    f = GeodesicField(boxes=far, lower=low, upper=up, goal=np.array([.6, 0, 0.]), spacing=h)
    P = np.stack(np.meshgrid(*[low[a] + h*np.arange(f.u.shape[a]) for a in range(3)], indexing="ij"), -1)
    exact = np.linalg.norm(P - f.goal, axis=-1)
    print(f"EMPTY h={h} cells={f.u.size} sdf={f.sdf_time*1e3:.0f}ms solve={f.solve_time*1e3:.0f}ms rounds={f.rounds} max_err={np.abs(f.u-exact).max()*100:.2f}cm")

# a wall spanning the full height, so the shortest way bends around its rounded end
wall = [box(0, -.25, 0, .1, 1.5, 3)]   # y in [-1, .5]
for h in (.04, .02, .01):
    f = GeodesicField(boxes=wall, lower=low, upper=up, goal=np.array([.6, 0, 0.]), spacing=h,
                      hard_clearance=.1, soft_clearance=.1001, minimum_speed=1.)
    x = np.array([-.6, 0., 0.])
    path = f.trace(x)
    # exact: tangent to the r=.1 circles at corners (-.05,.5),(.05,.5) joined by a straight piece
    r=.1; c=np.array([-.05,.5]); d=np.linalg.norm(c-x[:2]); tan=np.sqrt(d*d-r*r)
    ang = np.pi/2 - np.arctan2(c[1]-x[1], c[0]-x[0]) - 0
    heading = np.arctan2(.5, .55) + np.arcsin(r/d)
    exact = 2*tan + 2*r*heading + .1
    length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum() if path is not None else np.nan
    clear = min(f.signed_distance(p) for p in path) if path is not None else np.nan
    print(f"WALL h={h} exact={exact:.4f} V={f.lookup(x)[1]:.4f} traced={length:.4f} min_clear={clear:.4f} solve={f.solve_time*1e3:.0f}ms")

# every free start must reach the goal, in a world with a concave trap
trap = [box(.1, 0, 0, .05, .8, 3), box(-.15, .4, 0, .5, .05, 3), box(-.15, -.4, 0, .5, .05, 3)]
f = GeodesicField(boxes=trap, lower=low, upper=up, goal=np.array([.7, 0, 0.]), hard_clearance=.1, soft_clearance=.2)
rng = np.random.default_rng(0); stuck = outside = n = 0; worst = 9
while n < 300:
    x = rng.uniform(low, up)
    if f.signed_distance(x) <= .1: continue
    n += 1
    path = f.trace(x)
    if path is None: stuck += 1; continue
    worst = min(worst, min(f.signed_distance(p) for p in path))
print(f"TRAP starts={n} stuck={stuck} min_clear_on_paths={worst:.4f}")
xs = rng.uniform(low, up, (2000, 3)); t=time.perf_counter()
for x in xs: f.lookup(x)
print(f"lookup {(time.perf_counter()-t)/2000*1e6:.0f} us")
