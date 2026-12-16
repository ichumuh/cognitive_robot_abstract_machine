Plan
- cram2#1214 (collision matrix tool fits spheres) split into three: #1221 mesh sphere fitting, #1222 disabled-pair reasons, #1214 the tool, stacked on both

Done
- #1221 (mesh-sphere-fitting, ae7d29e72b) and #1222 (disabled-collision-reasons, 5016d094a5) opened as drafts from cram/main; tests and krrood check green there
- Both merged into sphere-fitting-tool (16bb14be8c), pushed; 261 tool/collision tests pass; #1214 description says it is stacked on them
- #1168 merged into cram/main
- #1222: DisabledCollisionReasons folded into CollisionSRDF (d243152092): save takes required reasons, load_disabled_pair_reasons; tool uses semDT enum; merged into sphere-fitting-tool (2b3a4660de); both pushed, 227 tests + krrood check green; #1222 description updated
- #1221 review fixes (63ef8b1b0e): interior sampling in the oriented bounding box, capped rounds (InteriorSamplingFailed), surface_point_count >= 1 (InvalidSurfacePointCount); merged into sphere-fitting-tool (3f0d51f049); both pushed; 266 tests green at 3f0d51f049; #1221 description updated. Refitting giving new spheres kept on purpose (resampling)
- #1221 speed-up (515b076b24): NumPy loss with hand-written gradient (matches CasADi to 1e-14), relative_loss_tolerance=1e-6 as L-BFGS-B ftol; 1.2/2.3/2.6x faster at 8/16/32 spheres, same quality; 38 tests + krrood check green at 515b076b24; pushed; #1221 description updated; merged into sphere-fitting-tool (90d95e893d, generate_orm ignore-list conflict resolved), pushed; 189 collision + 38 sphere + 38 tool tests and krrood check green at 90d95e893d

Next
- Review order: #1221 and #1222 (independent), then #1214; its diff shrinks as they merge
- Discuss #1222's api-break (DisabledPairReason removed, SRDF reasons and pair order) with the semDT code owners before review
- Follow-up PR: AllowAlwaysInCollision should count a pair once per try, not once per contact (code review 3)
