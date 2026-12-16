PR: cram2/cognitive_robot_abstract_machine#1238 (one test worker per logical processor in CI)

Plan:
- PYTEST_XDIST_AUTO_NUM_WORKERS=$(nproc) in the CI test step (ROS domains are already per process); measure every job against main

Done:
- workflow change 53183ddfbc, PR opened (maintenance); local giskardpy test_ros2_stuff with -n 4: 383 passed

Next:
- compare the CI run with recent main runs per job (duration, pytest time, memory); fill the Effect section
