Plan
- Get CI of SUTURO#127 (cram main into SUTURO main) green.

Done
- Merged suturo/main (talk action, speech engine, torso threshold) onto cram APIs.
- SUTURO analysis engines update the world before answering; SUTURO-side rule findings fixed.
- SUTURO#132 brings cram's setup_workspace.py (pr2_controllers, franka_description) to the CI image.

Next
- Once #132 merges and the image rebuilds, re-run #127's CI.
- krrood check stays red on ~70 findings in unchanged cram code: user chose to leave them.
- 3 tests in test_multi_robot_action_designator fail locally on pre-merge HEAD too.
