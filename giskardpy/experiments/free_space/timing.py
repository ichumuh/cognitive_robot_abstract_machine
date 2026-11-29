import sys; sys.argv=["bench.py","clutter","0","0","/dev/null","field"]
from bench import *
import geodesic_field as g
base = pr2_world([], mobile=True); prepare(base,(0.65,-0.40,0.75))
lower, upper = DEFAULT_BOUNDS
scenes=[]
for seed in range(6):
    w, goal, best, top = make_scene(base,"clutter",seed); scenes.append((boxes_of_world(w, robot_bodies_of(w)), goal, best))
start = tip_of(base)
for h in (0.02,0.03,0.04,0.05,0.06):
    rows=[]
    for boxes, goal, best in scenes:
        t=time.perf_counter()
        try:
            f=GeodesicField(boxes=boxes,lower=lower,upper=upper,goal=goal,spacing=h,hard_clearance=HARD,soft_clearance=SOFT)
        except Exception as e:
            print(h, e); continue
        total=time.perf_counter()-t
        t=time.perf_counter(); g.upwind_gradient(f.u,h); grad=time.perf_counter()-t
        t=time.perf_counter(); distance_transform=g.distance_transform_edt(~f.reachable,return_distances=False,return_indices=True); edt=time.perf_counter()-t
        p=f.trace(start)
        rows.append((f.sdf_time,f.solve_time,grad,edt,total,f.rounds, np.nan if p is None else length_of(p)/best))
    r=np.array(rows)*np.array([1e3]*5+[1,1]); print("h",h,"cells",f.u.size,"ms sdf/solve/grad/edt/total, rounds, length/shortest:",np.round(np.nanmedian(r[1:],axis=0),2).tolist(),"no route",int(np.isnan(r[:,-1]).sum()))
