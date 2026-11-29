"""Inspects the QP that fails in a run of stand. Usage: infeasible_debug.py <family> <seed> [hold]"""
import sys
import bench
from bench import *
from giskardpy.qp.exceptions import InfeasibleException, SolverReturnedFailureError
from giskardpy.qp.qp_controller import QPController

family, seed = sys.argv[1], int(sys.argv[2])
lower, upper = BOUNDS.get(family, DEFAULT_BOUNDS)
base = pr2_world([], mobile=True); prepare(base, (0.65, -0.40, 0.75))
world, goal, *_ = make_scene(base, family, seed)
made, trace = {}, []
original = METHODS["stand"]
def spy(**k):
    made["m"] = original(**k); return made["m"]
METHODS["stand"] = spy
QPController.report_unsolvable_problem = staticmethod(lambda *, qp_data: None)
solve = QPController._solve
def checked(self, *, qp_data):
    try:
        return solve(self, qp_data=qp_data)
    except (InfeasibleException, SolverReturnedFailureError) as error:
        print("FAILED", type(error).__name__, error)
        low, high = np.asarray(qp_data.box_lower_constraints), np.asarray(qp_data.box_upper_constraints)
        print("crossed bounds:", int((low > high).sum()), "largest", float((low - high).max()))
        from scipy.optimize import linprog
        import scipy.sparse as sp
        n = len(low)
        print("sizes", n, qp_data.equality_matrix.shape, qp_data.inequality_matrix.shape, type(self.qp_solver).__name__)
        E = sp.csr_matrix(qp_data.equality_matrix)
        e = np.asarray(qp_data.equality_bounds)
        rows = [sp.csr_matrix(qp_data.inequality_matrix)] if qp_data.inequality_matrix.shape[0] else []
        A = sp.vstack([rows[0], -rows[0]]).tocsr() if rows else None
        ub = np.concatenate([qp_data.inequality_upper_bounds, -np.asarray(qp_data.inequality_lower_bounds)]) if rows else None
        if rows:
            finite = np.isfinite(ub); A, ub = A[finite], ub[finite]
        for tolerance in (1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
            r = linprog(np.zeros(n), A_ub=A, b_ub=ub, A_eq=E, b_eq=e,
                        bounds=np.stack([low - tolerance, high + tolerance], 1), method="highs",
                        options=dict(primal_feasibility_tolerance=1e-10))
            print("bounds widened by", tolerance, "->", "feasible" if r.status == 0 else f"status {r.status}")
            if r.status == 0:
                break
        dofs = self.active_degrees_of_freedom
        k, m = self.config.prediction_horizon, len(dofs)
        steps = [k - 2, k]
        for d, dof in enumerate(dofs):
            velocity = [d + m * i for i in range(k - 2)]
            jerk = [m * (k - 2) + d + m * i for i in range(k)]
            mine = velocity + jerk
            system = E[:m * k][[d + m * i for i in range(k)]]
            if (system[:, [c for c in range(n) if c not in set(mine)]] != 0).nnz:
                print("rows of", dof.name, "refer to other variables"); continue
            for tolerance in (0.0, 1e-9, 1e-7, 1e-6, 1e-5, 1e-4, 1e-2, 1.0):
                r = linprog(np.zeros(len(mine)), A_eq=system[:, mine], b_eq=e[[d + m * i for i in range(k)]],
                            bounds=np.stack([low[mine] - tolerance, high[mine] + tolerance], 1), method="highs",
                            options=dict(primal_feasibility_tolerance=1e-10))
                if r.status == 0:
                    break
            if tolerance > 0:
                print("needs", tolerance, dof.name, "\n  velocity", low[velocity].round(6), high[velocity].round(6),
                      "\n  jerk", low[jerk].round(6), high[jerk].round(6), "state", self_state.get(dof.id))
        raise
QPController._solve = checked
self_state = {}
def record(w, tick):
    t = made["m"][0][0]
    self_state.update({d: (round(float(w.state[d].position), 5), round(float(w.state[d].velocity), 5), round(float(w.state[d].acceleration), 4)) for d in w.state.keys()})
    drive = w.get_body_by_name("base_footprint").parent_connection
    trace.append((tick, t.mode.value, [(round(float(w.state[d.id].velocity), 5), round(float(w.state[d.id].acceleration), 4)) for d in drive.active_dofs]))
try:
    print(execute_method(world, "stand", goal, lower=lower, upper=upper, hold="hold" in sys.argv, before_tick=record)["outcome"])
except Exception as error:
    print("RAISED", type(error).__name__, error if isinstance(error, (ValueError, TypeError, AttributeError, IndexError)) else "")
for row in trace[-12:]:
    print(row)
for c in sorted((c for c in world.connections if getattr(c, "active_dofs", None)), key=lambda c: str(c.name)):
    for d in c.active_dofs:
        s = world.state[d.id]
        lo, hi = d.limits.lower.position, d.limits.upper.position
        if abs(s.velocity) > 1e-3 and lo is not None and min(s.position - lo, hi - s.position) < 0.05:
            print("near limit", d.name, "pos", round(float(s.position), 4), (lo, hi), "v", round(float(s.velocity), 4), "a", round(float(s.acceleration), 3))
