PR: cram2/cognitive_robot_abstract_machine#1162 (hand COLLADA meshes to Bullet as OBJ; fixes sdt CI timeout on main)

Plan
- Stop handing .dae files to Bullet's COLLADA loader, which hangs on the warehouse ClutteringD box in CI

Done
- Located the hang via a temporary diagnostic run on #1161 (reverted); failing test, fix, local tests green, PR opened with bug-fix label

Next
- Nothing outstanding; #1161's CI needs this merged first, then a re-run
