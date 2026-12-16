PR: cram2/cognitive_robot_abstract_machine#1228 (tests start Giskard without visualization markers or the tf wait)

Plan:
- Giskard.publishes_visualization_markers and Giskard.existing_tf_waiting_time; tests switch both off

Done:
- markers off (ab08cf49af; CI: touched files 530 -> 430 worker-s); tf wait configurable, tests use 0 (59aa7543ed; local 498 -> 227 s, 68 passed); title and description updated

Next:
- CI result of 59aa7543ed; then per-worker ROS_DOMAIN_ID + more xdist workers
