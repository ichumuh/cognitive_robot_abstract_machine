Plan
- cram2#1214 (collision matrix tool fits spheres) split into three: #1221 mesh sphere fitting, #1222 disabled-pair reasons, #1214 the tool, stacked on both

Done
- #1221, #1222 opened as drafts from cram/main; both merged into sphere-fitting-tool; #1168 merged into cram/main
- #1222: reasons folded into CollisionSRDF (d243152092); description updated
- #1221: review fixes (63ef8b1b0e), NumPy loss speed-up (515b076b24); description updated
- #1214: matrix-cell click highlights the pair in RViz again (91a2fa28e9; cram/main 9c4565a5d8 skips empty modify_world blocks); 39 tool tests + krrood check green at 91a2fa28e9; pushed; description updated

Next
- #1214: commit and push the robot-switch fix (fresh tf frame names and marker deletion on load_urdf; uncommitted, 106 tests green)
- Review order: #1221 and #1222 (independent), then #1214; its diff shrinks as they merge
- Discuss #1222's api-break (DisabledPairReason removed, SRDF reasons and pair order) with the semDT code owners before review
- Follow-up PR: AllowAlwaysInCollision should count a pair once per try, not once per contact (code review 3)
