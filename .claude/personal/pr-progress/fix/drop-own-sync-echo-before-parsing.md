PR: cram2/cognitive_robot_abstract_machine#1161 (drop own world_sync echo before parsing)

Plan
- Drop a TopicSynchronizer's own echo right after json.loads, before ReceivedMessage.from_json

Done
- Failing test, fix via MessageOrigin.is_origin_of + StreamPositionField, tests green, benchmark numbers in PR, PR opened

Next
- Nothing outstanding; wait for review/CI
