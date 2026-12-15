PR: cram2/cognitive_robot_abstract_machine#1228 (tests start Giskard without visualization markers)

Plan:
- Giskard.publishes_visualization_markers; tests switch it off; measure the CI effect

Done:
- field, tests, 20 test sites switched off (ab08cf49af); draft PR opened with new-feature and api-break

Next:
- CI runs only once the draft is marked ready; compare the giskardpy job with main (~10.4 min pytest, ~1000 worker-s)
