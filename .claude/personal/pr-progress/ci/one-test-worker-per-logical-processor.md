PR: cram2/cognitive_robot_abstract_machine#1238 (one test worker per logical processor in CI)

Plan:
- PYTEST_XDIST_AUTO_NUM_WORKERS=$(nproc) in the CI test step (ROS domains are already per process); measure every job against main

Done:
- workflow change 53183ddfbc, PR opened (maintenance); CI run 49795106612 green: ROS-heavy libs -15..-19%, krrood +6%, short suites +13..+28%; Effect section filled

Next:
- decide: keep global, or set 4 workers only for giskardpy/coraplex/semantic_digital_twin/experiments via test_environments
