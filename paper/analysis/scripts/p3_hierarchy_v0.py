#!/usr/bin/env python3
"""p3_hierarchy_v0.py -- the method/basis hierarchy recomputed with the Legendre V0 of each curve
(decision of 2026-12-10: V0 for everything built from the three-site curves).

Same settings as Workflow_NH3Ng/scripts/16_hierarchy.py (lighter DVR [2.4, 45] A with 900 points;
classical B12 at 100 and 296.15 K), with V0 = Legendre isotropic term of the three site splines
(below the first point: the wall of the three-site mean, as in the workflow); tail C6 of V0 = the
Legendre combination of the site C6^t.
Output: paper/analysis/data_p3/p3_hierarchy_v0.json.
"""
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(ANALYSIS))
WF = os.path.join(ROOT, "Workflow_NH3Ng", "data")
sys.path.insert(0, os.environ.get("DVRKING", os.path.join(ROOT, "DVRKing")))  # clone of github.com/rafaelfv27/DVRKing
import potentials as P      # noqa: E402
import rovib                # noqa: E402
import complexation as CX    # noqa: E402
import virial as VI         # noqa: E402

CM = 8.0655439
M_NH3 = 17.0305
M_NG = {"He": 4.002602, "Ne": 20.1797, "Ar": 39.9480, "Kr": 83.7980}
XS = np.array([-1.0, 1.0, 0.37688])
WV0 = np.linalg.inv(np.polynomial.legendre.legvander(XS, 2))[0]
METH = ("sapt0", "sapt2", "sapt2+", "sapt2+(3)", "sapt2+3", "mp2", "mp4", "ccsd", "ccsd(t)")
BAS = ("jun-cc-pvdz", "aug-cc-pvdz", "jun-cc-pvtz", "aug-cc-pvtz", "aug-cc-pvqz", "aug-cc-pv5z")


def mu(g):
    return M_NG[g] * M_NH3 / (M_NG[g] + M_NH3)


def rd(g, name):
    path = os.path.join(WF, g, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return np.array([float(r["R_angstrom"]) for r in rows]), np.array([float(r["E_meV"]) for r in rows]) * CM


def sw(R, E):
    try:
        s = P.Spline(R, E)
        if s.V0 >= 100.0:
            return s
    except ValueError:
        pass
    return P.Spline(R, E, wall=P.fit_ilj(R, E)[0])


def v0(g, met, bas):
    m = rd(g, "%s_%s_mean.csv" % (met, bas))
    s = [rd(g, "%s_%s_s%d.csv" % (met, bas, k)) for k in (1, 2, 3)]
    if m is None or any(x is None for x in s):
        return None
    mean = sw(*m)
    sites = [sw(*x) for x in s]
    V = P.LegendreSites(sites, XS, Rlow=max(x[0][0] for x in s), wall=mean).component(0)
    V.C6 = float(WV0 @ np.array([x.C6 for x in sites]))
    return V, m[0][0], m[0][-1]


t0 = time.time()
RES = {}
for g in ("He", "Ne", "Ar", "Kr"):
    RES[g] = {}
    for met in METH:
        for bas in BAS:
            try:
                r = v0(g, met, bas)
            except Exception as ex:          # a curve that cannot be represented is reported, not hidden
                print("%s %s %s: failed (%s)" % (g, met, bas, ex), flush=True)
                RES[g]["%s|%s" % (met, bas)] = {"error": str(ex)}
                continue
            if r is None:
                continue
            V, lo, hi = r
            Rm, Vm = V.minimum(lo, hi)
            lv = rovib.all_levels(V, mu(g), 2.4, 45.0, 900)
            out = dict(De=float(-Vm / CM), Rm=float(Rm), nv=len(lv.get(0, [])))
            if lv:
                A = CX.association(lv, np.array([90.0]), mu(g))
                out.update(K90=float(A["K"][0]), dG90=float(A["dG0"][0]))
            C6 = max(V.C6, 0.0)
            out["B100"] = float(VI.B_classical(V, 100.0, C6=C6, Rt=40.0, lo=0.8, hi=40.0))
            out["B296"] = float(VI.B_classical(V, 296.15, C6=C6, Rt=40.0, lo=0.8, hi=40.0))
            out["C6neg"] = bool(V.C6 <= 0)
            RES[g]["%s|%s" % (met, bas)] = out
            print("%s %-9s %-12s De %7.3f Rm %.3f nv %d dG90 %s B296 %8.2f (%.0f s)"
                  % (g, met, bas, out["De"], out["Rm"], out["nv"], "%.3f" % out["dG90"] if "dG90" in out else "-",
                     out["B296"], time.time() - t0), flush=True)
    json.dump(RES, open(os.path.join(ANALYSIS, "data_p3", "p3_hierarchy_v0.json"), "w"), indent=1)
print("done")
