Plan
- Get CI of SUTURO#127 (cram main into SUTURO main) green.

Done
- Merged suturo/main (talk action, speech engine, torso threshold) onto cram APIs.
- SUTURO analysis engines update the world before answering; SUTURO-side rule findings fixed.

Next
- SUTURO's CI image lacks pr2_controllers and franka_description (built from suturo/main's
  setup_workspace.py): this breaks every ORM build. Needs the image rebuilt; user decides how.
- ~70 krrood check findings in unchanged cram code (diff spans the whole cram merge): user decides.
- 3 tests in test_multi_robot_action_designator fail locally on pre-merge HEAD too.
