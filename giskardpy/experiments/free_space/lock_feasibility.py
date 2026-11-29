"""
Checks, without a robot, whether locking a degree of freedom again and again stays feasible.

From a moving state, a step anywhere between the bounds of a lock is taken, and the next
bounds have to leave a way to come to rest again.
"""
import numpy as np, sys
from scipy.optimize import linprog
import krrood.symbolic_math.symbolic_math as sm
from krrood.symbolic_math.symbolic_math import FloatVariable, Scalar, VariableParameters
from giskardpy.qp.pos_in_vel_limits import SlowdownProfile
from giskardpy.qp.qp_controller_config import QPControllerConfig
from giskardpy.qp.jerk_limited_braking import JerkLimitedBraking

config = QPControllerConfig.create_with_simulation_defaults()
H, dt = config.prediction_horizon, config.control_time_step.total_seconds()
print("horizon", H, "dt", dt, "braking time", config.braking_time, "resting steps", config.number_of_resting_steps)
v, a, j = FloatVariable("v"), FloatVariable("a"), FloatVariable("j")
profile = SlowdownProfile.immediate(
    current_velocity=v, current_acceleration=a, target_velocity_profile=sm.Vector.zeros(size=H), jerk_limit=j,
    time_step=Scalar(dt), prediction_horizon=H, skip_first=sm.Scalar.const_false())
f = profile.velocity.compile(parameters=VariableParameters.from_lists([v, a, j]), sparse=False)
P = lambda v, a, j: np.array(f(np.array([v, a, j]))).ravel()

def dynamics():
    """Accelerations and jerks as linear functions of the velocities, with the last two at zero."""
    n = H - 2
    V = np.vstack([np.eye(n), np.zeros((2, n))])
    return n, V

def feasible(v0, a0, J, bounds, sense=0):
    n, V = dynamics()
    D = np.vstack([V[:1], np.diff(V, axis=0)]) / dt
    d = np.zeros(H); d[0] = -v0 / dt
    JJ = np.vstack([D[:1], np.diff(D, axis=0)]) / dt
    jj = np.diff(np.concatenate([[a0], d])) / dt
    c = np.zeros(n); c[0] = sense
    r = linprog(c, A_ub=np.vstack([JJ, -JJ]), b_ub=np.concatenate([J - jj, J + jj]) + 1e-9, bounds=bounds, method="highs")
    return r

for limit in (0.6, 0.5):
    J = JerkLimitedBraking.from_braking_time(velocity_limit=limit, braking_time=config.braking_time, time_step=config.control_time_step).jerk_limit
    rng = np.random.default_rng(0)
    bad_first = bad_later = cases = beyond = 0
    example = None
    for _ in range(1500):
        v0, a0 = rng.uniform(-limit, limit), rng.uniform(-1, 1) * np.sqrt(J * limit)
        free = [(-limit, limit)] * (H - 2)
        if feasible(v0, a0, J, free).status != 0:
            continue
        cases += 1
        for step in range(12):
            p = P(v0, a0, J)
            beyond += bool(np.abs(p[H - 2:]).max() > 1e-6)
            bounds = [(min(q, 0) - 1e-7, max(q, 0) + 1e-7) for q in p[:H - 2]]
            # the solver may take any step the bounds leave it, so its extremes are tried
            r = feasible(v0, a0, J, bounds, sense=rng.choice([-1, 1]))
            if r.status != 0:
                if step == 0: bad_first += 1
                else: bad_later += 1
                if example is None or step < example[0]:
                    example = (step, v0, a0, J, p)
                break
            v1 = r.x[0]
            v0, a0 = v1, (v1 - v0) / dt
    print(f"limit {limit} jerk {J:.2f}: {cases} feasible states, infeasible when locked at once {bad_first}, later {bad_later}, profiles not at rest in time {beyond}")
    if example:
        step, v0, a0, J, p = example
        ac = np.diff(np.concatenate([[v0], p])) / dt; je = np.diff(np.concatenate([[a0], ac])) / dt
        print("  example at step", step, "v", round(v0, 4), "a", round(a0, 3)); print("  profile", p.round(4)); print("  jerk/limit", (je / J).round(3))
