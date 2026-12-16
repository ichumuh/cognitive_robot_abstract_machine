PR: cram2/cognitive_robot_abstract_machine#1228 (tests start Giskard without visualization markers)

Plan:
- Giskard.publishes_visualization_markers; tests switch it off; measure the CI effect

Done:
- field, tests, 20 test sites switched off (ab08cf49af); PR opened (ready) with new-feature and api-break; CI: touched files 530 -> 430 worker-s

Next:
- Wait for review; next speed-up: the fixed 5 s sleep in TFPublisher.create_with_ignore_existing_tf (~73% of each Giskard setup, ~300 worker-s per CI run); then per-worker ROS_DOMAIN_ID + more xdist workers
