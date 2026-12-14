PR #1184 (cram2) - ActionServerTask binds only its action.

Plan:
- Address review feedback.

Done:
- Renamed DerivedGenericParameter.type_fixed_by to derived_type (LucaKro's naming comment), pushed 30b5d760b8, thread replied to and resolved.

Next:
- Two griplink.py review threads from ichumuh are still open: subclass of a concrete griplink task can't be built from configuration; GriplinkPresetActionServerTask can be instantiated.
