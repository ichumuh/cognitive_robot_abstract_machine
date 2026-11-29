import sys; sys.argv=["run.py","wall","0"]
from run import *
from krrood.symbolic_math.symbolic_math import VariableParameters
w = pr2_world([], mobile=True); prepare(w,(0.65,-0.40,0.75))
b = w.get_body_by_name("base_footprint"); tip=w.get_kinematic_structure_entity_by_name(TIP)
print("base", base_of(w).round(2).tolist())
E = w.compose_forward_kinematics_expression(b, tip).position[:-1]
f = E.compile(parameters=VariableParameters.from_lists(w.state.position_float_variables), sparse=False)
x = np.array(w.state.positions); keys = w.state.keys()
dofs=[w.get_connection_by_name(j).dof for j in START if j.startswith("r_")]+[w.get_connection_by_name("torso_lift_joint").dof]
rng=np.random.default_rng(0); P=[]
for _ in range(60000):
    q=x.copy()
    for d in dofs:
        lo=d.limits.lower.position; hi=d.limits.upper.position
        q[keys.index(d.id)] = rng.uniform(lo if lo is not None else -np.pi, hi if hi is not None else np.pi)
    P.append(np.array(f(q)).ravel()[:3])
P=np.array(P); rho=np.linalg.norm(P[:,:2],axis=1); np.save("reach_samples.npy",P)
for z in np.arange(0.3,1.7,0.1):
    m=abs(P[:,2]-z)<0.05; print("z",round(z,1),"n",m.sum(),"rho 5/50/95/99/max",np.percentile(rho[m],[5,50,95,99,100]).round(2).tolist())
for name in ("base_link","torso_lift_link","r_shoulder_pan_link","l_shoulder_pan_link","head_tilt_link","r_upper_arm_link"):
    k=w.get_body_by_name(name); bb=k.collision.as_bounding_box_collection_in_frame(b).bounding_box()
    print(name,"x",round(bb.min_x,2),round(bb.max_x,2),"y",round(bb.min_y,2),round(bb.max_y,2),"z",round(bb.min_z,2),round(bb.max_z,2))
