"""Compact table of t3_orbit_consistency.jsonl (errors relative to the smooth streaming rate). Usage: show_t3.py FILE"""
import json, sys
ops = ["native", "sbp_4_1_production", "sbp_4_1_origin", "sbp_4_2_production", "sbp_4_2_origin"]
for l in open(sys.argv[1]):
    d = json.loads(l)
    print("ns %d nvpar %d nmu %d vmax %.1f  active %s" % (d["ns"], d["nvpar"], d["nmu"], d["vmax"], d["active_fraction"]))
    print("   %-11s %-6s " % ("state", "region") + " ".join("%19s" % o for o in ops))
    for st in ("maxwellian", "energy", "v_only", "smooth"):
        for reg in ("all", "inner"):
            print("   %-11s %-6s " % (st, reg) + " ".join("%19.2e" % d[f"{st}:{o}:{reg}"] for o in ops))
