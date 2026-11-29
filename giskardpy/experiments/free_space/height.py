import sys; sys.argv=["run.py","wall","0"]
from run import *
for name, scene in SCENES.items():
    base = pr2_world([]); prepare(base, scene["start"])
    add_boxes(base, scene["boxes"]); start=tip_of(base); goal=np.array(scene["goal"])
    boxes = boxes_of_world(base, set(base.robot_bodies_with_collision))
    L=lambda p: round(float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()),3)
    p,_=gcs_path(base,start,goal)
    print(name,"start",start.round(2)); print("gcs",L(p),"max z",p[:,2].max().round(2)); print(p.round(3).tolist())
    for soft in (HARD+1e-3, SOFT):
        f=GeodesicField(boxes=boxes,lower=LOWER,upper=UPPER,goal=goal,hard_clearance=HARD,soft_clearance=soft)
        t=f.trace(start); print("field soft",soft,None if t is None else (L(t),"max z",t[:,2].max().round(2),"min x",t[:,0].min().round(2)))
