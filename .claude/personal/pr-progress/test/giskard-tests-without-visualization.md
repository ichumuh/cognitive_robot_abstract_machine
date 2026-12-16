PR: cram2/cognitive_robot_abstract_machine#1228 (tests start Giskard without visualization markers or the tf wait)

Plan:
- Giskard.publishes_visualization_markers and Giskard.existing_tf_waiting_time; tests switch both off

Done:
- markers off (ab08cf49af; CI: touched files 530 -> 430 worker-s); tf wait configurable, tests use 0 (59aa7543ed; local 498 -> 227 s, 68 passed); CI run 49770521379: touched files 154 worker-s, suite 643 (main median 1097), job 11.0 min; UR test off too (510c609c43): UR 30 -> 14 worker-s, run 49778468243 on EPYC 9V74: suite 852 vs main 1094/1330 on that CPU

Next:
- Wait for review; next: per-worker ROS_DOMAIN_ID + more xdist workers
