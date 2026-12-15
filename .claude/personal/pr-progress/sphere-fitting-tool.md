Plan
- cram2#1214 (collision matrix tool fits spheres) split into three: #1221 mesh sphere fitting, #1222 disabled-pair reasons, #1214 the tool, stacked on both

Done
- #1221 (mesh-sphere-fitting, ae7d29e72b) and #1222 (disabled-collision-reasons, 5016d094a5) opened as drafts from cram/main; tests and krrood check green there
- Both merged into sphere-fitting-tool (16bb14be8c), pushed; 261 tool/collision tests pass; #1214 description says it is stacked on them
- #1168 merged into cram/main
- #1222: saving the matrix keeps reasons already in the file (78633a4e0c); merged into sphere-fitting-tool (295306636f); both pushed, 226 collision/tool tests pass

Next
- Review order: #1221 and #1222 (independent), then #1214; its diff shrinks as they merge
- Discuss #1222's api-break (DisabledPairReason removed, SRDF reasons and pair order) with the semDT code owners before review
- Follow-up PR: AllowAlwaysInCollision should count a pair once per try, not once per contact (code review 3)
