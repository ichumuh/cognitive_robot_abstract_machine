PR: cram2/cognitive_robot_abstract_machine#1208 (fix flaky underspecified trials)

Plan:
- Simulated executor waits for threaded node work after each tick, so it takes no simulated time

Done:
- ThreadedNode.wait_until_finished + SimulatedPlanExecutor._wait_for_threaded_work, with cramph and coraplex tests (6aae25e5d8)
- PR opened with bug-fix and new-feature labels (cram2 has no `bug` label)

Next:
- Address CI results or review comments when the user asks
