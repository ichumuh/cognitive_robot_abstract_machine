Plan
- Move collision spheres from the collision matrix onto Body (geometry on the body, rule only picks the checks)

Done
- Body.collision_spheres + update_collision_spheres; robot loads SRDF spheres at setup
- SubstituteSpheresInExternalChecks holds only the robot; matrix asks is_checked_by_spheres
- Bullet detector builds sphere objects at sync; tests updated, ORM regenerated, all green (uncommitted)

Next
- Commit and push when asked; PR cram2#1168 becomes api-break (Body ORM schema); update its description
