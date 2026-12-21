Plan
- cram2#1275: BulletCollisionDetector uses the prepared distance query of giskardpy_bullet_bindings 1.1.0 (SemRoCo/bullet3#3, released)

Done
- bullet3: PreparedDistanceQuery + get_closest_prepared, version 1.1.0, build pins (cibuildwheel<4, scikit_build<1, numpy<2.3); PR #3 merged, v1.1.0 tagged and on PyPI
- cram: prepare_bullet_query (collision_matrix_to_bullet_query unchanged, no api-break), pin 1.1.0 (8d6dd5ade3); 693 tests green against the PyPI wheel; draft PR #1275, label maintenance

Next
- #1275: CI running on 25131c7495 (merged cram/main, kept krrood 26.12.0 and bindings 1.1.0)
- Local cram-env still has 1.0.1: pip install giskardpy_bullet_bindings==1.1.0 when this merges
- Profiling follow-ups (not started): QP recompile per motion start (400-900 ms), gen2 GC pauses (gc.freeze), Python collision consumers (0.18 ms per tick)
