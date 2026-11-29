import numpy as np, time
from fast_field import *
rng=np.random.default_rng(1); from scipy.spatial.transform import Rotation
boxes=[]
for _ in range(6):
    T=np.eye(4); T[:3,:3]=Rotation.random(random_state=int(rng.integers(1e6))).as_matrix(); T[:3,3]=rng.uniform([.5,-1,.4],[1.5,.8,1.4]); boxes.append(ObstacleBox(root_T_box=T,size=rng.uniform(.1,.4,3)))
for h in (0.03,0.05):
    kw=dict(boxes=boxes,lower=np.array([-.4,-1.5,.2]),upper=np.array([1.9,1.3,1.7]),goal=np.array([1.8,1.2,1.6]),spacing=h,hard_clearance=.1,soft_clearance=.2)
    FastGeodesicField(**kw); a=GeodesicField(**kw); t=time.perf_counter(); b=FastGeodesicField(**kw); t=time.perf_counter()-t
    f=np.isfinite(a.u); print(h,"sdf diff",abs(a.sdf-b.sdf).max(),"same reach",(f==np.isfinite(b.u)).all(),"u diff",abs(a.u[f]-b.u[f]).max(),"ms sdf",round(1e3*b.sdf_time),"solve",round(1e3*b.solve_time),"total",round(1e3*t))
