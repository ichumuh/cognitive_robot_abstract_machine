PR #1184 (cram2) - ActionServerTask binds only its action.

Plan:
- Address review feedback.

Done:
- All three review threads fixed, replied to and resolved: rename type_fixed_by -> derived_type (30b5d760b8); griplink subclass built as itself + unbound ActionServerTask refused at construction (3f76ad2526). PR description updated.

Next:
- Wait for CI (json round trips, Franka/PR2, coraplex griplink plan tests not runnable locally: pr2_controllers_msgs missing).
