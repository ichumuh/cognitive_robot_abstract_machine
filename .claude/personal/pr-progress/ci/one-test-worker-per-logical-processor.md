PR: cram2/cognitive_robot_abstract_machine#1238 (more test workers for the libraries whose tests wait)

Plan:
- PYTEST_XDIST_AUTO_NUM_WORKERS=4 for giskardpy, coraplex, semantic_digital_twin, experiments via test_environments (ROS domains are already per process)

Done:
- workflow change 53183ddfbc, PR opened (maintenance); CI run 49795106612 green: ROS-heavy libs -15..-19%, krrood +6%, short suites +13..+28%; Effect section filled; switched to per-library setting (4c4aa50347), layout tests 23 passed, title and description updated

Next:
- check the next CI run: the four libraries keep the gain, the rest are back at main; the 4 jobs report "4 workers"
