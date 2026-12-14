Plan
- A body with collision spheres is checked by them in every check; PR2 on by default

Done
- Spheres on Body, loaded from and saved to the SRDF; one body_to_bullet_objects map in BulletCollisionDetector (up to 8a2726d54b)
- Opened cram2#1185 (per-child contacts in the Bullet bindings), linked from the PR description
- ddcac60665 pushed: review of 2026-12-14 addressed, all threads resolved; avoided-contact limit and AllowAlwaysInCollision deliberately unchanged
- 57c8eafb56 pushed (after merging cram/main): Naren's and Tigul's comments addressed (collision_srdf_file, PR2.base_buffer_zone_distance classproperty, test names); threads resolved, PR description updated
- f1bebfb47c pushed: update_collision_spheres refuses non-spheres (sunava), c->contact rename that 57c8eafb56 missed; sunava's override-set thread answered by user (leave as is)
- 3fd521981f pushed: CollisionSRDF owns the SRDF file (matrix and spheres), replaces SRDFCollisionSpheres and SelfCollisionMatrixRule's SRDF methods (Tigul); PR description updated
- bdc7bc0520 pushed: CollisionSRDF moved to semantic_digital_twin.adapters.srdf; PR description updated
- ac60f63030,fad80c84b3 pushed: collision matrix tool survives broken SRDF files (code review 4 and 5) and forgets pairs of the previous file or robot; PR description updated

Next
- Code review 1: floor contacts use up the PR2 base's 4 slots, so it rocks at a wall; proposed a rule that ignores Floor-annotated bodies for base_link and the front casters, waiting for the user's go
- Follow-up PR (collision matrix tool / sphere fitting): AllowAlwaysInCollision should count a pair once per try, not once per contact (code review 3)
- Decided: shoulder lift links stay unchecked, also without spheres (code review 2)
- Discuss the api-break (PR2 default behaviour, Body schema) with the semDT/Giskard code owners before review
