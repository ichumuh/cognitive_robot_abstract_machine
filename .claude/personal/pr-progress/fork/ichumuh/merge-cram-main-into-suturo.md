Plan
- Get CI of SUTURO#127 (cram main into SUTURO main) green.

Done
- Merged suturo/main onto cram APIs; SUTURO#132 rebuilt the CI image (merged 2026-12-21).
- Second CI round fixed (speech ticking, JsonAction, iai_objects bowl, PumasNavigation to giskardpy,
  robokudo world updates); torso test searches with HSRBHeadCenterCamera (264b521a10).
- Merged cram main up to #1275 (22430ab9ea): cramera_bridge dropped, split base-goal thresholds,
  peer RealRobotPlanExecutor. PR description lists SUTURO changes and cram updates.

Next
- CI of 22430ab9ea read: all green but krrood check (69 findings, all in files equal to cram2 main);
  small_packages tests were skipped behind it.
- SUTURO's action pins must go to the cramera repository's names.py now.
- krrood check stays red on ~70 findings in unchanged cram code: user chose to leave them.
- tiago other_arm_is_moving tests fail locally on clean cram/main too.
