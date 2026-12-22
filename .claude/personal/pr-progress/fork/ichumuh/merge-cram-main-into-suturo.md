Plan
- Get CI of SUTURO#127 (cram main into SUTURO main) green.

Done
- Merged suturo/main onto cram APIs; SUTURO#132 rebuilt the CI image (merged 2026-12-21).
- Second CI round fixed (speech ticking, JsonAction, iai_objects bowl, PumasNavigation to giskardpy,
  robokudo world updates); torso test searches with HSRBHeadCenterCamera (264b521a10).
- Merged cram main up to #1275 (22430ab9ea), then up to #1221 (3c3633ca1e, no conflicts): cramera_bridge dropped, split base-goal thresholds,
  peer RealRobotPlanExecutor. PR description lists SUTURO changes and cram updates.
- Review: RoboKudo parameter renames (func, outlier removal, ros_package_name) fixed with tests
  (b4d265a3e0); GPSR tests not runnable locally (face_recognition missing in venv).

Next
- CI of 22430ab9ea read: all green but krrood check (69 findings, all in files equal to cram2 main);
  small_packages tests were skipped behind it.
- SUTURO's action pins must go to the cramera repository's names.py now.
- krrood check stays red on ~70 findings in unchanged cram code: user chose to leave them.
- tiago other_arm_is_moving tests fail locally on clean cram/main too.
- Reviewer questions open for the user: duplicate objects past 20 cm/2x size -> AmbiguousDetection
  (cram2 ObjectMatcher + coraplex); GPSR lacks WorldUpdatingAnnotator, cram2's world-updating
  test only discovers top-level analysis engines (reviewer offered to add it after the merge).
- cram main has more stale parameter names: pose_use_euler_angles, test_full_ae_execution cluster
  parameters, min_points_threshold.
