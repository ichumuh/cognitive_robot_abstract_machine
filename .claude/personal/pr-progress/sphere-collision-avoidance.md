Plan
- A body with collision spheres is checked by them in every check; PR2 on by default

Done
- 1c18945f0a pushed: per-check rule removed, shoulder-pan pair off in SRDF, single-pair check returns closest contact
- CollisionSphere and RobotCollisionSpheres replaced by SRDFCollisionSpheres (loads onto and saves from bodies); tests pass, not committed

Next
- Commit and push the replacement when asked; add it to the PR description's api-break section
- Discuss the api-break (PR2 default behaviour, Body schema) with the semDT/Giskard code owners before review
