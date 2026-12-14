#!/usr/bin/env python3
"""p3_hierarchy_split.py -- basis-set and method effects separated in the hierarchy (P3, Major 2).

Reads Workflow_NH3Ng/data/hierarchy.json (read only). For each gas:
  method effect = spread over the five SAPT levels at a fixed basis set (aTZ, aQZ, a5Z);
  basis effect  = change of each SAPT level from aTZ to aQZ (and aQZ to a5Z for He).
Observables: De (meV), dG0(90 K) (kJ/mol), B12(296.15 K) (cm3/mol).
Output: paper/analysis/data_p3/p3_hierarchy_split.json (+ printed table).
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(ANALYSIS))
H = json.load(open(os.path.join(ROOT, "Workflow_NH3Ng", "data", "hierarchy.json")))
SAPT = ("sapt0", "sapt2", "sapt2+", "sapt2+(3)", "sapt2+3")
OBS = (("De", "meV"), ("dG90", "kJ/mol"), ("B296", "cm3/mol"))
out = {}
for g in ("He", "Ne", "Ar", "Kr"):
    out[g] = {"method_at_fixed_basis": {}, "basis_at_fixed_method": {}}
    for bas in ("aug-cc-pvtz", "aug-cc-pvqz", "aug-cc-pv5z"):
        vals = {m: H[g].get("%s|%s" % (m, bas)) for m in SAPT}
        vals = {m: v for m, v in vals.items() if v and v.get("dG90") is not None}
        if len(vals) < 2:
            continue
        row = {}
        for o, _ in OBS:
            xs = [v[o] for v in vals.values()]
            row[o] = (min(xs), max(xs), max(xs) - min(xs))
        row["n"] = len(vals)
        out[g]["method_at_fixed_basis"][bas] = row
        print("%s %s (n=%d) method spread: De %.2f-%.2f (%.2f); dG90 %.3f-%.3f (%.3f); B296 %.1f-%.1f (%.1f)"
              % (g, bas, len(vals), *row["De"], *row["dG90"], *row["B296"]))
    for (b1, b2) in (("aug-cc-pvtz", "aug-cc-pvqz"), ("aug-cc-pvqz", "aug-cc-pv5z")):
        for m in SAPT:
            v1, v2 = H[g].get("%s|%s" % (m, b1)), H[g].get("%s|%s" % (m, b2))
            if not (v1 and v2 and v1.get("dG90") is not None and v2.get("dG90") is not None):
                continue
            d = {o: v2[o] - v1[o] for o, _ in OBS}
            d["De_rel"] = v2["De"] / v1["De"] - 1
            out[g]["basis_at_fixed_method"]["%s:%s->%s" % (m, b1, b2)] = d
            print("   %s %s %s->%s: dDe %+.2f meV (%+.1f%%); d dG90 %+.3f; dB296 %+.1f"
                  % (g, m, b1[-3:], b2[-3:], d["De"], 100 * d["De_rel"], d["dG90"], d["B296"]))
json.dump(out, open(os.path.join(ANALYSIS, "data_p3", "p3_hierarchy_split.json"), "w"), indent=1)
