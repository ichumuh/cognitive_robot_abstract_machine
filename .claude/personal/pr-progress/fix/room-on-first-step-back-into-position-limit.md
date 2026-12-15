<!-- BEGIN-PR-PROGRESS -->
## PR progress: cram2#1225 (fix/room-on-first-step-back-into-position-limit)

### Plan
- Past a position limit, the first-step velocity bound starts from v + a*dt and asks for returning_jerk_fraction (0.5) of a jerk step back, so the QP keeps room

### Done
- Fix in giskardpy/qp/dof_limits.py; unit test (room at rest/drifting) and end-to-end test (drifting past upper limit returns, 4 settings)
- test_qp + test_motion_statechart: 918 passed, 2 failures also on main (missing pr2_controllers_msgs)
- PR opened with label bug-fix (upstream has no `bug` label)

### Next
- Replay the two HSR dumps / try on the HSR
- Wait for CI and review
<!-- END-PR-PROGRESS -->
