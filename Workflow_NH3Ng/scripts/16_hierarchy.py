#!/usr/bin/env python3
"""16_hierarchy.py -- from the hierarchy of levels of calculation to the observables: the propagated uncertainty.

For each curated isotropic mean (script 10: 4 gases x methods x basis sets, 3 sites):
  De, Rm (spline); number of levels at J = 0; q, K and dG0 at 90 K (direct sum, lightest DVR);
  classical B12 at 296.15 K and at 100 K, plus the WK1 correction.
Shows the spread of each observable across the hierarchy (SAPT0..SAPT2+3, MP2, MP4, CCSD, CCSD(T))
and where the article's best case and CCSD(T) in the largest basis set fall.
Usage (from the Workflow_NH3Ng folder):  python scripts/16_hierarchy.py > output/16_hierarchy.txt
"""
import csv
import json
import os
import time

import numpy as np

from _harness import spline_with_wall, DATA, GASES, MEV_CM, reduced_mass, note, summary, section, title, check
import complexation as CX
import potentials as P
import rovib
import virial as VI

METHODS = ("sapt0", "sapt2", "sapt2+", "sapt2+(3)", "sapt2+3", "mp2", "mp4", "ccsd", "ccsd(t)")
BASES = ("jun-cc-pvdz", "aug-cc-pvdz", "jun-cc-pvtz", "aug-cc-pvtz", "aug-cc-pvqz", "aug-cc-pv5z")
BEST = {"He": ("sapt2+", "aug-cc-pv5z"), "Ne": ("sapt2+", "aug-cc-pv5z"),
        "Ar": ("sapt0", "aug-cc-pvqz"), "Kr": ("sapt0", "aug-cc-pvqz")}
EXPER = {"He": 2.45, "Ne": 5.55, "Ar": 13.60, "Kr": 17.70}


def read_mean(g, met, bas):
    p = os.path.join(DATA, g, "%s_%s_mean.csv" % (met, bas))
    if not os.path.exists(p):
        return None
    with open(p) as f:
        r = csv.reader(f)
        next(r)
        d = np.array([[float(x) for x in l[:2]] for l in r])
    return d[:, 0], d[:, 1]


title("16 - HIERARCHY OF LEVELS OF CALCULATION -> OBSERVABLES (PROPAGATED UNCERTAINTY)")
T0 = time.time()
RES = {}
for g in GASES:
    section("%s: De, Rm, levels, K(90 K), dG0(90 K), B(100 K), B(296 K)" % g)
    mu = reduced_mass(g)
    print("  %-10s %-12s %8s %7s %3s %10s %8s %9s %9s %8s %s"
          % ("method", "basis", "De/meV", "Rm/A", "nv", "K(90K)", "dG0", "B(100K)", "B(296K)", "WK1", "notes"))
    RES[g] = {}
    for met in METHODS:
        for bas in BASES:
            d = read_mean(g, met, bas)
            if d is None:
                continue
            R, E = d
            Ecm = E * MEV_CM
            sp, wall = spline_with_wall(R, Ecm)
            notes = "ILJ wall" if wall == "ILJ" else ""
            if not (sp.C6 > 0):
                notes += " C6<0"
            Rm, Vm = sp.minimum(R[0], R[-1])
            lv = rovib.all_levels(sp, mu, 2.4, 45.0, 900)
            if not lv:
                print("  %-10s %-12s %8.4f %7.3f   0  (no bound state)" % (met, bas, -Vm / MEV_CM, Rm))
                RES[g][(met, bas)] = dict(De=-Vm / MEV_CM, Rm=Rm, nv=0)
                continue
            A = CX.association(lv, np.array([90.0]), mu)
            B100 = VI.B_classical(sp, 100.0, C6=max(sp.C6, 0.0), Rt=40.0, lo=0.8, hi=40.0)
            B296 = VI.B_classical(sp, 296.15, C6=max(sp.C6, 0.0), Rt=40.0, lo=0.8, hi=40.0)
            wk = VI.B_wk(sp, 296.15, mu, 1, Rt=40.0, lo=0.8, hi=40.0)
            tag = " <- article" if (met, bas) == BEST[g] else ""
            print("  %-10s %-12s %8.4f %7.3f %3d %10.3e %8.3f %9.2f %9.2f %8.3f %s%s"
                  % (met, bas, -Vm / MEV_CM, Rm, len(lv[0]), A["K"][0], A["dG0"][0], B100, B296, wk, notes, tag))
            RES[g][(met, bas)] = dict(De=-Vm / MEV_CM, Rm=Rm, nv=len(lv[0]), K90=A["K"][0], dG90=A["dG0"][0],
                                      B100=B100, B296=B296, WK1=wk)
    # spread over the large basis sets (aug-cc-pvtz and above), SAPT only
    sel = [v for (m, b), v in RES[g].items() if b in ("aug-cc-pvtz", "aug-cc-pvqz", "aug-cc-pv5z")
           and m.startswith("sapt") and v["nv"] > 0]
    if sel:
        for k in ("De", "K90", "dG90", "B296"):
            xs = np.array([s[k] for s in sel])
            print("  SAPT in aug-cc-pVTZ..5Z (%d curves): %-5s from %.4g to %.4g (mean %.4g)" % (len(xs), k, xs.min(), xs.max(), xs.mean()))
    ct = [(b, v) for (m, b), v in RES[g].items() if m == "ccsd(t)"]
    if ct:
        b, v = max(ct, key=lambda x: BASES.index(x[0]))
        print("  CCSD(T)/%s: De = %.4f meV, B(296 K) = %.2f ; experimental (Pirani) De = %.2f meV" % (b, v["De"], v.get("B296", np.nan), EXPER[g]))
    check("%s: at least one curve per SAPT method (5 methods) with bound states" % g,
          len({m for (m, b), v in RES[g].items() if m.startswith("sapt") and v["nv"] > 0}) == 5)

section("Summary: sensitivity of the observables to De along the hierarchy")
for g in GASES:
    pts = [v for v in RES[g].values() if v["nv"] > 0 and v["De"] > 0.3 * EXPER[g]]
    De = np.array([p["De"] for p in pts])
    lnK = np.log(np.array([p["K90"] for p in pts]))
    B = np.array([p["B296"] for p in pts])
    sK = np.polyfit(De * MEV_CM, lnK, 1)[0]
    sB = np.polyfit(De, B, 1)[0]
    print("  %s (%d curves with De > 30 %% of experiment): d ln K(90 K)/dDe = %.4f per cm^-1 (1/kT = %.4f) ;"
          " dB(296 K)/dDe = %.2f cm^3/mol per meV" % (g, len(pts), sK, 1.4387769 / 90.0, sB))
    if g in ("Ar", "Kr"):
        check("%s: ln K grows with the well with a slope between 0.5 and 1.5 times 1/kT (at 90 K)" % g,
              0.5 < sK / (1.4387769 / 90.0) < 1.5, "%.2f" % (sK / (1.4387769 / 90.0)))
    else:
        check("%s: few bound states -> ln K responds to the well more strongly than 1/kT (states appear and disappear)" % g,
              sK / (1.4387769 / 90.0) > 1.5, "%.2f times 1/kT" % (sK / (1.4387769 / 90.0)))
    check("%s: B(296 K) becomes more negative with the well (dB/dDe < 0)" % g, sB < 0)
note("An error of 1 meV in the well (8 cm^-1) changes K(90 K) by a factor ~exp(8/62.6) = 1.14 and B(296 K) by dB/dDe:"
     " this is the scale of the uncertainty that the level of calculation transmits to the properties.")

with open(os.path.join(DATA, "hierarchy.json"), "w") as f:
    json.dump({g: {"%s|%s" % k: v for k, v in RES[g].items()} for g in GASES}, f, indent=1)
print("  (%.0f s)" % (time.time() - T0))
summary()
