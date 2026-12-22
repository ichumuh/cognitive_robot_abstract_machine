Plan
- cram2#1214 (collision matrix tool fits spheres) split into three: #1221 mesh sphere fitting, #1222 disabled-pair reasons, #1214 the tool, stacked on both

Done
- #1221 merged into cram/main; #1168 merged into cram/main
- #1222: reasons folded into CollisionSRDF (d243152092); description updated
- #1214: cram/main merged in (8fe1a20734, generate_orm.py conflict: ValuesAndSlopes -> ResidualPenalty) and fork commits merged (bfb6fc1c27); 44 sphere + 41 tool tests green; no conflicts with cram/main at bfb6fc1c27; pushed

Next
- #1214: commit and push the robot-switch fix (fresh tf frame names and marker deletion on load_urdf; still uncommitted in the main checkout)
- Review order: #1222, then #1214; its diff shrinks as they merge
- Discuss #1222's api-break (DisabledPairReason removed, SRDF reasons and pair order) with the semDT code owners before review
- Follow-up PR: AllowAlwaysInCollision should count a pair once per try, not once per contact (code review 3)
