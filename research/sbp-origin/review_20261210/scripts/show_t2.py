"""Compact table of t2_origin_dense.jsonl. Usage: show_t2.py FILE"""
import json, sys
cols = [("inv", "invariance_GLZ"), ("cont", "continuity_species_cell"), ("dens", "density_total_species"),
        ("Emax", "energy_sym_max_eig"), ("Eabs", "energy_sym_abs_over_scale"), ("ptot", "momentum_total"),
        ("ketot", "kinenergy_total"), ("dT rate", "temperature_pert_rate"), ("maxRe", "max_real_eig"),
        ("rho", "spectral_radius"), ("Pc", "proj_constraint")]
print("%-8s %-48s " % ("scheme", "case") + " ".join("%9s" % c[0] for c in cols))
for l in open(sys.argv[1]):
    d = json.loads(l)
    print("%-8s %-48s " % (d["scheme"], d["case"][:48]) + " ".join("%9.1e" % d[c[1]] for c in cols))
    if len(d["momentum_species"]) > 1:
        print(" " * 58 + "per species p: %s  ke: %s" % (["%.1e" % x for x in d["momentum_species"]], ["%.1e" % x for x in d["kinenergy_species"]]))
