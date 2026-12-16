PR: cram2/cognitive_robot_abstract_machine#1238 (more test workers for the libraries whose tests wait)

Plan:
- PYTEST_XDIST_AUTO_NUM_WORKERS=4 for giskardpy, coraplex, semantic_digital_twin via test_environments (ROS domains are already per process)

Done:
- 4 workers for all (run 49795106612): waiting libs -15..-19%, computing libs slower -> per library (4c4aa50347)
- run 49812196498: coraplex -24%, sdt -27%, giskardpy ~-22%; experiments failed on lost world-sync messages (pre-existing bug, main loses some too) -> experiments back to 2 workers (0e6eff34a4); description updated

Next:
- CI of 0e6eff34a4 should be green; the lost-world-update bug is a separate bug-fix PR if the user wants it
