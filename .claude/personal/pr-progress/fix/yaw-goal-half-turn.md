## PR #1203 (fix/yaw-goal-half-turn)

Plan
- Yaw goal turns half a turn at full speed; BaseHeading keeps its heading near the point it heads for.

Done
- CI fix 25ccba0252: yaw constraint closes the angle to the goal (not only the current yaw), so Stretch carry no longer spirals round its goal; regression test with StillProgressing; PR description updated.

Next
- Check the CI run on 25ccba0252 (coraplex carry tests on Stretch could not run locally: pr2_controllers_msgs missing).
