Plan
- Get CI of SUTURO#127 (cram main into SUTURO main) green.

Done
- Merged suturo/main onto cram APIs; SUTURO#132 rebuilt the CI image (merged 2026-12-21).
- Second CI round fixed: speech nodes ticked by coraplex, talk test on JsonAction, search demo
  bowl from iai_objects, PumasNavigation moved to giskardpy ros2_nodes, SUTURO actions pinned
  in cramera_bridge, robokudo world updates; 3 tests updated with the user's approval.

Next
- Read the CI of 264b521a10 once it finishes (cramera_bridge tests could not run locally).
- krrood check stays red on ~70 findings in unchanged cram code: user chose to leave them.
- Torso test fixed (264b521a10): it searches with HSRBHeadCenterCamera, since cram made the Xtion the default.
- PR description lists SUTURO changes and cram updates (#1040..#1220); cram main is 34 PRs further.
