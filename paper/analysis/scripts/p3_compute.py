#!/usr/bin/env python3
"""p3_compute.py -- P3 of the revision after the internal report (06_report_Sandro_Paper.pdf).

Reads the curated curves of Workflow_NH3Ng/data/<gas>/*.csv (read only) and runs DVRKing
(../../DVRKing/DVRKing) for:
  A. validation: the published reference results are reproduced (mean of SAPT0/aQZ for Kr,
     V0 of Ar) before anything new is computed;
  B. the single selection rule: De and Rm of the three-site mean and of the Legendre V0 for every
     SAPT curve in the largest basis set of each gas;
  C. both isotropic potentials (mean, V0) of the selected levels, and of SAPT0/aQZ for Kr:
     bound states, constants, thermodynamics, classical/WK1/anisotropic B12;
  D. isotopic masses (14N, 1H, 4He, 20Ne, 40Ar, 84Kr): B0, first stretch spacing, D0;
  E. long-range and wall parameters of the representations (C6t, C8t) for the SI.
Output: paper/analysis/data_p3/p3_results.json (+ printed log).
Usage (from paper/analysis):  python scripts/p3_compute.py
"""
import csv
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(ANALYSIS))
WF = os.path.join(ROOT, "Workflow_NH3Ng", "data")
sys.path.insert(0, os.environ.get("DVRKING", os.path.join(ROOT, "DVRKing")))  # clone of github.com/rafaelfv27/DVRKing
import potentials as P      # noqa: E402  (DVRKing)
import rovib                # noqa: E402
import complexation as CX    # noqa: E402
import virial as VI         # noqa: E402

OUT = os.path.join(ANALYSIS, "data_p3")
os.makedirs(OUT, exist_ok=True)

# constants (CODATA 2018), as in the workflow
H, KB, C_CM, EV = 6.62607015e-34, 1.380649e-23, 2.99792458e10, 1.602176634e-19
C2 = H * C_CM / KB
CM = 1e-3 * EV / (H * C_CM)            # cm-1 per meV
MHZ = C_CM * 1e-6                      # MHz per cm-1
M_NH3 = 17.0305
M_NG = {"He": 4.002602, "Ne": 20.1797, "Ar": 39.9480, "Kr": 83.7980}
# isotopic masses (u): 14N 1H3, 4He, 20Ne, 40Ar, 84Kr
M_NH3_ISO = 14.0030740 + 3 * 1.00782503
M_NG_ISO = {"He": 4.00260325, "Ne": 19.99244018, "Ar": 39.96238312, "Kr": 83.91149773}
XS = [-1.0, 1.0, 0.37688]               # cos(theta) of sites 1-3
GRID = (2.2, 60.0, 1610)                # production DVR grid
WALL_LIMIT = 100.0                      # cm-1, rule of the workflow (_harness.spline_with_wall)
BEAM = {"He": (2.45, 3.70), "Ne": (5.55, 3.67), "Ar": (13.60, 3.83), "Kr": (17.70, 3.94)}
LARGEST = {"He": "aug-cc-pv5z", "Ne": "aug-cc-pv5z", "Ar": "aug-cc-pvqz", "Kr": "aug-cc-pvqz"}
SAPT = ("sapt0", "sapt2", "sapt2+", "sapt2+(3)", "sapt2+3")
T_B = (50.0, 100.0, 238.15, 253.15, 273.15, 296.15)
T_G = np.array([30.0, 60.0, 90.0, 120.0, 150.0, 200.0, 298.15])


def mu(g, iso=False):
    m1, m2 = (M_NH3_ISO, M_NG_ISO[g]) if iso else (M_NH3, M_NG[g])
    return m1 * m2 / (m1 + m2)


def read_csv(g, name):
    path = os.path.join(WF, g, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        r = csv.DictReader(f)
        rows = [{k: float(v) for k, v in row.items()} for row in r]
    return rows


def spline_with_wall(R, Ecm):
    """The workflow rule: exponential wall if the first point is >= 100 cm-1, else ILJ wall."""
    R, Ecm = np.asarray(R, float), np.asarray(Ecm, float)
    try:
        sp = P.Spline(R, Ecm)
        if sp.V0 >= WALL_LIMIT:
            return sp, "exponential"
    except ValueError:
        pass
    ilj, _ = P.fit_ilj(R, Ecm)
    return P.Spline(R, Ecm, wall=ilj), "ILJ"


def potentials(g, met, bas):
    """mean spline and Legendre V0 (with the workflow construction) for one curve."""
    m = read_csv(g, "%s_%s_mean.csv" % (met, bas))
    if m is None:
        return None
    R = np.array([r["R_angstrom"] for r in m])
    E = np.array([r["E_meV"] for r in m]) * CM
    mean, wall = spline_with_wall(R, E)
    sites, R0s = [], []
    for s in (1, 2, 3):
        d = read_csv(g, "%s_%s_s%d.csv" % (met, bas, s))
        Rs = np.array([r["R_angstrom"] for r in d])
        Es = np.array([r["E_meV"] for r in d]) * CM
        sites.append(spline_with_wall(Rs, Es)[0])
        R0s.append(Rs[0])
    leg = P.LegendreSites(sites, XS, Rlow=max(R0s), wall=mean)
    return dict(mean=mean, wall=wall, V0=leg.component(0), V1=leg.component(1), V2=leg.component(2),
                leg=leg, sites=sites, R=R, Rlo=R[0], Rhi=R[-1])


def minimum(V, lo, hi):
    Rm, Vm = V.minimum(lo, hi)
    return float(Rm), float(-Vm / CM)       # (Rm in A, De in meV)


def constants(lv):
    """Dunham constants from E(v,0), v = 0-3, and E(v,1), v = 0-2 (SI eq S-constants)."""
    if len(lv.get(0, [])) < 4 or len(lv.get(1, [])) < 3:
        return None
    e0, e1 = lv[0], lv[1]
    d1, d2, d3 = e0[1] - e0[0], e0[2] - e0[0], e0[3] - e0[0]
    D1, D2 = e1[1] - e1[0], e1[2] - e1[0]
    wy = (3 * d1 - 3 * d2 + d3) / 6
    wx = (13 * d1 - 11 * d2 + 3 * d3) / 4
    we = (141 * d1 - 93 * d2 + 23 * d3) / 24
    ae = (-12 * D1 + 4 * D2 + 4 * we - 23 * wy) / 8
    ge = (-2 * D1 + D2 + 2 * wx - 9 * wy) / 4
    Be = 0.5 * (e1[0] - e0[0]) + 0.5 * ae - 0.25 * ge
    return dict(we=we, wexe=wx, weye=wy, ae=ae, ge=ge, Be=Be)


def summary(V, g, iso=False, thermo=True):
    m_ = mu(g, iso)
    lv = rovib.all_levels(V, m_, *GRID)
    out = dict(nv=len(lv.get(0, [])), Jmax=max(lv) if lv else -1,
               N=int(sum(len(e) for e in lv.values())),
               g=int(sum((2 * J + 1) * len(e) for J, e in lv.items())),
               E00=float(lv[0][0]) if lv else None,
               E0_J0=[float(x) for x in lv.get(0, [])],
               dE01=float(lv[1][0] - lv[0][0]) if 1 in lv else None,
               dE10=float(lv[0][1] - lv[0][0]) if len(lv.get(0, [])) > 1 else None,
               const=constants(lv))
    if out["dE01"] is not None:
        out["B0_cm"] = out["dE01"] / 2
        out["B0_MHz"] = out["dE01"] / 2 * MHZ
    if thermo and lv:
        A = CX.association(lv, T_G, m_)
        out["thermo"] = {k: [float(x) for x in A[k]] for k in ("T", "q", "K", "dG0", "dH0", "dS0")}
        f = lambda T: float(CX.association(lv, np.array([T]), m_)["dG0"][0])
        out["Tstar"] = float(brentq(f, 1.0, 200.0)) if f(1.0) < 0 < f(200.0) else None
    return out, lv


def b12(V, g, C6=None):
    m_ = mu(g)
    res = {}
    for T in T_B:
        bc = float(VI.B_classical(V, T, C6=C6, Rt=40.0, lo=0.8, hi=40.0))
        b1 = float(VI.B_wk(V, T, m_, 1, Rt=40.0, lo=0.8, hi=40.0))
        res["%.2f" % T] = dict(Bcl=bc, WK1=b1)
    return res


def b12_aniso(pot):
    xg, wg = np.polynomial.legendre.leggauss(40)
    ori = [pot["leg"].orientation(x) for x in xg]
    return {"%.2f" % T: dict(legendre=float(VI.B_anisotropic(ori, T, weights=wg / 2, lo=0.8, hi=40.0)),
                             mayer3=float(VI.B_anisotropic(pot["sites"], T, lo=0.8, hi=40.0)))
            for T in (238.15, 296.15)}


RES = {"validation": {}, "selection": {}, "potentials": {}, "iso": {}, "tails": {}}
t0 = time.time()

# ---------------------------------------------------------------- A. validation
print("A. validation against the published values")
pk = potentials("Kr", "sapt0", "aug-cc-pvqz")
s, _ = summary(pk["mean"], "Kr")
print("  Kr SAPT0/aQZ mean: De = %.4f meV (paper 16.7713); E(0,0) = %.4f (paper -116.1768); N = %d (191);"
      " dG(90) = %.4f (1.711)" % (minimum(pk["mean"], pk["Rlo"], pk["Rhi"])[1], s["E00"], s["N"],
                                   s["thermo"]["dG0"][2]))
RES["validation"]["Kr_sapt0_mean"] = dict(E00=s["E00"], N=s["N"], dG90=s["thermo"]["dG0"][2])
pa = potentials("Ar", "sapt0", "aug-cc-pvqz")
bv = VI.B_classical(pa["V0"], 296.15, C6=None, Rt=40.0, lo=0.8, hi=40.0)
bm = VI.B_classical(pa["mean"], 296.15, C6=pa["mean"].C6, Rt=40.0, lo=0.8, hi=40.0)
print("  Ar SAPT0/aQZ: B12(296.15) mean = %.2f (paper -24.18); V0 = %.2f (paper -22.57)" % (bm, bv))
RES["validation"]["Ar_B296"] = dict(mean=float(bm), V0=float(bv))
ok = (abs(s["E00"] + 116.1768) < 2e-3 and s["N"] == 191 and abs(bm + 24.18) < 0.02 and abs(bv + 22.57) < 0.02)
print("  validation %s (%.0f s)" % ("OK" if ok else "FAILED", time.time() - t0))
if not ok:
    json.dump(RES, open(os.path.join(OUT, "p3_results.json"), "w"), indent=1)
    sys.exit("validation failed: stop before computing anything new")

# ---------------------------------------------------------------- B. selection rule
print("B. single selection rule: SAPT curves in the largest basis set of each gas")
for g in ("He", "Ne", "Ar", "Kr"):
    RES["selection"][g] = {}
    for met in SAPT:
        p = potentials(g, met, LARGEST[g])
        if p is None:
            continue
        Rm, De = minimum(p["mean"], p["Rlo"], p["Rhi"])
        Rv, Dv = minimum(p["V0"], p["Rlo"], p["Rhi"])
        RES["selection"][g][met] = dict(mean=(De, Rm), V0=(Dv, Rv))
        print("  %s %-9s %s: mean %7.3f meV at %.3f A (%+5.1f%%); V0 %7.3f meV at %.3f A (%+5.1f%%)"
              % (g, met, LARGEST[g], De, Rm, 100 * (De / BEAM[g][0] - 1), Dv, Rv, 100 * (Dv / BEAM[g][0] - 1)))
    cand = [k for k in SAPT if k in RES["selection"][g]]
    for kind in ("mean", "V0"):
        best = min(cand, key=lambda k: abs(RES["selection"][g][k][kind][0] - BEAM[g][0]))
        print("    rule on the %s selects %s" % (kind, best))
        RES["selection"][g]["best_" + kind] = best

# ---------------------------------------------------------------- C. both isotropic potentials
print("C. both isotropic potentials of the selected levels (and SAPT0/aQZ of Kr)")
CASES = [("He", "sapt2+", "aug-cc-pv5z"), ("Ne", "sapt2+", "aug-cc-pv5z"), ("Ar", "sapt0", "aug-cc-pvqz"),
         ("Kr", "sapt2+", "aug-cc-pvqz"), ("Kr", "sapt0", "aug-cc-pvqz")]
for g, met, bas in CASES:
    key = "%s|%s|%s" % (g, met, bas)
    p = potentials(g, met, bas)
    RES["potentials"][key] = {"wall": p["wall"]}
    for kind in ("mean", "V0"):
        V = p[kind]
        Rm, De = minimum(V, p["Rlo"], p["Rhi"])
        sm, lv = summary(V, g)
        sm.update(De=De, Rm=Rm)
        sm["B12"] = b12(V, g, C6=(p["mean"].C6 if kind == "mean" else None))
        RES["potentials"][key][kind] = sm
        print("  %s %s/%s %-4s: De %.3f meV, Rm %.3f, nv %d, N %d, Jmax %d, E00 %.4f, dE10 %.3f, dG(90) %.3f,"
              " B(296.15) %.2f (%.0f s)" % (g, met, bas, kind, De, Rm, sm["nv"], sm["N"], sm["Jmax"], sm["E00"],
                                          sm["dE10"] or np.nan, sm["thermo"]["dG0"][2],
                                          sm["B12"]["296.15"]["Bcl"], time.time() - t0))
    RES["potentials"][key]["aniso"] = b12_aniso(p)
    RES["tails"][key] = dict(C6t=float(p["mean"].C6), C8t=float(p["mean"].C8), R1=float(p["R"][0]),
                             RN=float(p["R"][-1]), wall=p["wall"])
    json.dump(RES, open(os.path.join(OUT, "p3_results.json"), "w"), indent=1)

# ---------------------------------------------------------------- D. isotopic masses
print("D. isotopic masses (14NH3, 4He, 20Ne, 40Ar, 84Kr): B0, first stretch spacing, D0")
for g, met, bas in CASES:
    key = "%s|%s|%s" % (g, met, bas)
    p = potentials(g, met, bas)
    RES["iso"][key] = {}
    for kind in ("mean", "V0"):
        sm, _ = summary(p[kind], g, iso=True, thermo=False)
        RES["iso"][key][kind] = dict(B0_cm=sm.get("B0_cm"), B0_MHz=sm.get("B0_MHz"), dE10=sm["dE10"],
                                     D0=-sm["E00"], E0_J0=sm["E0_J0"])
        print("  %s %s/%s %-4s: B0 = %s MHz, nu_s = %s cm-1, D0 = %.3f cm-1"
              % (g, met, bas, kind, "%.1f" % sm["B0_MHz"] if sm.get("B0_MHz") else "-",
                 "%.3f" % sm["dE10"] if sm["dE10"] else "-", -sm["E00"]))
json.dump(RES, open(os.path.join(OUT, "p3_results.json"), "w"), indent=1)
print("done in %.0f s; wrote %s" % (time.time() - t0, os.path.join(OUT, "p3_results.json")))
