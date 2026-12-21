## PR progress: feat/observation-data (cram2#1274, draft)

### Plan
- cramph: observations carry an `Observation` dataclass beside their truth value; history, ORM and reports keep it
- Follow-up PR (coraplex/giskardpy): pick reports the measured grasp as its observation; carry and place consume it

### Done
- Observation, ObservationData, tick take-over rule, node accessors, history changes only on change, ORM JSON column, reported node states, FunctionCall payload, Statechart.record_state
- Tests added; all cramph test dirs pass locally; pushed, draft PR opened
- Merged cram2 main (53a4fe08e8): record_state takes time; reports carry data only for nodes the copy does not tick; cramph tests pass

### Next
- Push the merge commit to origin/feat/observation-data
- Wait for CI on cram2#1274; discuss the ORM schema change with the cramph code owners
- Report data does not use world-entity references yet - needed before payloads hold a Body
