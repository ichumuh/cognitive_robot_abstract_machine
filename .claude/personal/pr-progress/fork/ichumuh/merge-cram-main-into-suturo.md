Plan
- Get CI of SUTURO#127 (cram main into SUTURO main) green.

Done
- Merged suturo/main onto cram APIs; SUTURO#132 rebuilt the CI image (merged 2026-12-21).
- Second CI round fixed: speech nodes ticked by coraplex, talk test on JsonAction, search demo
  bowl from iai_objects, PumasNavigation moved to giskardpy ros2_nodes, SUTURO actions pinned
  in cramera_bridge, robokudo world updates; 3 tests updated with the user's approval.

Next
- Read the CI of 9125e3e7b6 once it finishes (cramera_bridge tests could not run locally).
- krrood check stays red on ~70 findings in unchanged cram code: user chose to leave them.
- test_a_surface_search_raises_the_torso_just_high_enough fails in CI and on pre-merge HEAD.
