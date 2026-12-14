Plan
- A body with collision spheres is checked by them in every check; PR2 on by default

Done
- 9fb379a19d pushed: SRDFCollisionSpheres loads spheres onto and saves them from bodies (CollisionSphere/RobotCollisionSpheres gone); PR description updated
- BulletCollisionDetector: one body_to_bullet_objects map (spheres or exact shape) replaces the parallel sphere bookkeeping; 8a2726d54b pushed, PR description updated
- Opened cram2#1185 (per-child contacts in the Bullet bindings), linked from the PR description
- ddcac60665 pushed: review of 2026-12-14 addressed, all threads resolved; avoided-contact limit and AllowAlwaysInCollision deliberately unchanged

Next
- Discuss the api-break (PR2 default behaviour, Body schema) with the semDT/Giskard code owners before review
