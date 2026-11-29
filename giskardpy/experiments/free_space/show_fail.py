import json,sys
for r in map(json.loads,open(sys.argv[1])):
    if r["outcome"]!="reached": print("   ",{k:r.get(k) for k in ('seed','outcome','message','error_cm','driving_s','switches','base_cost_start','base_cost_end','limits','close')})
