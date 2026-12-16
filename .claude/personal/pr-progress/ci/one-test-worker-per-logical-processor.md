PR: cram2/cognitive_robot_abstract_machine#1238 (more test workers for the libraries whose tests wait)

Plan:
- PYTEST_XDIST_AUTO_NUM_WORKERS=4 for giskardpy, coraplex, semantic_digital_twin via test_environments (ROS domains are already per process)

Done:
- workflow change 53183ddfbc, PR opened (maintenance); CI run 49795106612 green: ROS-heavy libs -15..-19%, krrood +6%, short suites +13..+28%; Effect section filled; switched to per-library setting (4c4aa50347), layout tests 23 passed, title and description updated

Next:
- run 49812196498 (includes merged #1228): coraplex -24%, sdt -27%, giskardpy ~-22% vs #1228 runs; experiments +13% and failed (stretch process-boundary test: Giskard world update not within 30 s; 12/12 pass with 2 workers, 1/2 with 4) -> cause is lost world-sync messages (KEEP_LAST 1000; main logs them too, 0-6 per job), not starvation; experiments back to 2 workers (0e6eff34a4), description updated
- Next: CI of 0e6eff34a4 should be green; the lost-world-update bug is a separate bug-fix PR if the user wants it
