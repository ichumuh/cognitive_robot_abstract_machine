"""Prints the failed runs, and with "all" every run. Usage: show_base.py <results.jsonl> [all]"""
import json, sys
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r["outcome"] == "reached" and "all" not in sys.argv:
        continue
    print(r["family"], r["seed"], r["method"], r["outcome"], r.get("message", ""), "err", r.get("error_cm"), "s", r.get("seconds"),
          "base", r.get("base_m"), "turn", r.get("base_turn_deg"), r.get("limits", ""), r.get("close", ""), "|", r.get("events"))
