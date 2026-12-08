PR #1168 (cram2): Check robots against obstacles by collision spheres

Plan
- Get the PR reviewed and merged; the sphere-fitting-tool PR follows on top of it.

Done
- Spheres in the SRDF, sphere rule, one Bullet object per sphere, tuned PR2 spheres, caster rule.
- Window and wall tests with and without spheres (176bc1b4df), pushed to origin; PR opened with label new-feature.

Next
- The user drags old_window, sphere_window, old_wall, sphere_wall.webm onto the placeholders in the PR description.
- Merge sphere-collision-avoidance into sphere-fitting-tool when that branch moves on.
