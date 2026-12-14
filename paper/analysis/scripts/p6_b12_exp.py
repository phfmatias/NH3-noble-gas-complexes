#!/usr/bin/env python3
"""p6_b12_exp.py -- B12 at the temperatures of the NH3-He and NH3-Ar measurements and on a 150-450 K grid,
for the comparison with experiment (article: Fig. 5, Fig. 6b, Fig. S4, SI tables of B12).

Measurements (stored in the output for the figures and tables):
  Elias et al., Ber. Bunsenges. Phys. Chem. 90, 342 (1986), Table 4: NH3-He, 238.0-296.2 K
  Glowka, Fluid Phase Equilib. 78, 285 (1992), Table 2: NH3-He and NH3-Ar, 298.15-423.15 K
  Schramm et al., Ber. Bunsenges. Phys. Chem. 95, 615 (1991), Table 3: NH3-Ar, 238.15-296.15 K
Computed (cm3/mol):
  v00   isotropic term of the CCSD(T) surface, c.m. frame (reference of the main text): Bcl, WK1, WK2,
        exactly as p4_reference.py
  full  full CCSD(T) surface with rigid NH3 (He, Ar): Bcl_an and the parts of B_an^(1), as p5_quantum_aniso.py
  V0cc  Legendre V0 of the three CCSD(T) site curves, R from N (Ne, Ar, Kr as p4_loreau.py; He from
        p5_gubbels.json): Bcl, WK1, WK2 -- the three-site construction applied to the surface
  V0sapt Legendre V0 of the SAPT2+3 curves in the largest basis set (He aug-cc-pV5Z; Ne, Ar, Kr aug-cc-pVQZ),
        as p3_hierarchy_v0.py: Bcl, WK1, WK2
Checks against the published values are printed (tolerance 0.01 cm3/mol).
Output: paper/analysis/data_p3/p6_b12_exp.json.
Usage (from paper/analysis): python scripts/p6_b12_exp.py <REF folder>
"""
import io
import json
import os
import sys
import time
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.dirname(HERE)
D3 = os.path.join(ANALYSIS, "data_p3")


def load_defs(name, stop):
    """definitions of an existing script, up to (not including) the line `stop`."""
    src = open(os.path.join(HERE, name), encoding="utf-8").read().split(stop)[0]
    ns = {"__file__": os.path.join(HERE, name)}
    exec(compile(src, name + "_defs", "exec"), ns)
    return ns


A5 = load_defs("p5_quantum_aniso.py", "t0 = time.time()\nREF = sys.argv[1]")   # loads p4_reference, p4_loreau
R4 = A5["ns"]                                                     # p4_reference namespace
L4 = R4["ns"]                                                     # p4_loreau namespace
H3 = load_defs("p3_hierarchy_v0.py", "t0 = time.time()")
Surface, P, VI, mu = A5["Surface"], A5["P"], A5["VI"], R4["mu"]
C6_PUB, EHA6, v00_cm, gubbels_v00 = R4["C6_PUB"], R4["EHA6"], R4["v00_cm"], R4["gubbels_v00"]
field, evaluate, top, surf_fun, KF = A5["field"], A5["evaluate"], A5["top"], A5["surf_fun"], A5["KF"]

TE = {"Elias": [238.0, 253.0, 273.0, 296.2],
      "Schramm": [238.15, 253.15, 273.15, 296.15],
      "Glowka": [298.15, 323.15, 348.15, 373.15, 398.15, 423.15]}
TG = [float(t) for t in np.arange(150.0, 451.0, 10.0)]
TALL = sorted(set(TG) | {t for v in TE.values() for t in v})
KEY = lambda T: "%.2f" % T
EXP = {
    "He": {"Elias1986": dict(T=TE["Elias"], B=[15.6, 17.2, 20.1, 20.8], err=[5.0, 5.0, 4.0, 4.0]),
           "Glowka1992": dict(T=TE["Glowka"], B=[9.2, 11.6, 13.6, 15.1, 16.9, 17.2],
                              err=[2.0, 2.0, 1.5, 1.0, 0.5, 0.5])},
    "Ar": {"Schramm1991": dict(T=TE["Schramm"], B=[-73.0, -62.0, -52.0, -43.0], err=[15.0, 10.0, 9.0, 6.0]),
           "Glowka1992": dict(T=TE["Glowka"], B=[-39.3, -29.0, -22.5, -17.2, -13.4, -10.3],
                              err=[3.0, 3.0, 2.0, 1.5, 0.5, 0.5])}}
SAPT = {"He": ("sapt2+3", "aug-cc-pv5z"), "Ne": ("sapt2+3", "aug-cc-pvqz"),
        "Ar": ("sapt2+3", "aug-cc-pvqz"), "Kr": ("sapt2+3", "aug-cc-pvqz")}


def b_iso(V, g, C6):
    """classical B12 and the Wigner-Kirkwood terms on TALL, with the settings of p4_reference.py."""
    m = mu(g)
    out = {}
    for T in TALL:
        out[KEY(T)] = dict(Bcl=float(VI.B_classical(V, T, C6=C6, Rt=40.0, lo=0.8, hi=40.0)),
                           WK1=float(VI.B_wk(V, T, m, 1, Rt=40.0, lo=0.8, hi=40.0)),
                           WK2=float(VI.B_wk(V, T, m, 2, Rt=40.0, lo=0.8, hi=40.0)))
    return out


def check(label, new, old):
    ok = abs(new - old) <= 0.01
    print("  check %-40s %10.3f vs %10.3f  %s" % (label, new, old, "ok" if ok else "MISMATCH"), flush=True)
    return ok


t0 = time.time()
REF = sys.argv[1]
Z = zipfile.ZipFile(os.path.join(REF, "184303_1_supplements.zip"))
SRC = {"Ar": os.path.join(REF, "abinitio.txt"), "Ne": io.StringIO(Z.read("abinitio_nh3ne.txt").decode()),
       "Kr": io.StringIO(Z.read("abinitio_nh3kr.txt").decode())}
OLD_R = json.load(open(os.path.join(D3, "p4_reference.json")))
OLD_L = json.load(open(os.path.join(D3, "p4_loreau.json")))
OLD_A = json.load(open(os.path.join(D3, "p5_quantum_aniso.json")))
OLD_H = json.load(open(os.path.join(D3, "p3_hierarchy_v0.json")))
G5 = json.load(open(os.path.join(D3, "p5_gubbels.json")))
OUT = {"T": TALL, "Texp": TE, "exp": EXP, "sapt": {g: "%s|%s" % v for g, v in SAPT.items()}}
ALLOK = True

for g in ("He", "Ne", "Ar", "Kr"):
    o = OUT[g] = {}
    print("%s (%.0f s)" % (g, time.time() - t0), flush=True)
    # v00, c.m. frame (reference)
    if g == "He":
        Vc = gubbels_v00("cm")
        S = None
    else:
        S = Surface(SRC[g])
        Rc, vc = v00_cm(S)
        Vc = P.Spline(Rc, vc, c6=C6_PUB[g] * EHA6)
    o["v00"] = b_iso(Vc, g, Vc.C6)
    for T in ("238.15", "296.15"):
        ALLOK &= check("%s v00 Bcl %s" % (g, T), o["v00"][T]["Bcl"], OLD_R["%s|cm" % g]["B"][T]["Bcl"])
        ALLOK &= check("%s v00 WK1 %s" % (g, T), o["v00"][T]["WK1"], OLD_R["%s|cm" % g]["B"][T]["WK1"])
    # Legendre V0 of the three CCSD(T) site curves (R from N)
    if g == "He":
        Vs = gubbels_v00("V0_3site")
        old = OLD_R["He|V0_3site"]["B"]["296.15"]["Bcl"]
    else:
        th3 = 180.0 - L4["THETA_NH_OURS"]
        sites = [S.curve(0.0, 0.0), S.curve(180.0, 0.0), S.curve(th3, 0.0)]
        xs = np.array([-1.0, 1.0, np.cos(np.radians(L4["THETA_NH_OURS"]))])
        wV0 = np.linalg.inv(np.polynomial.legendre.legvander(xs, 2))[0]
        Vs = L4["pot"](S.R, sum(wi * s for wi, s in zip(wV0, sites)), g)
        old = OLD_L[g]["V0_3site"]["obs"]["B"]["296.15"]
    o["V0cc"] = b_iso(Vs, g, Vs.C6)
    ALLOK &= check("%s V0 of the CCSD(T) sites Bcl 296.15" % g, o["V0cc"]["296.15"]["Bcl"], old)
    # Legendre V0 of the SAPT2+3 curves, largest basis set
    met, bas = SAPT[g]
    V, lo, hi = H3["v0"](g, met, bas)
    o["V0sapt"] = b_iso(V, g, max(V.C6, 0.0))
    ALLOK &= check("%s V0 %s/%s Bcl 296.15" % (g, met, bas), o["V0sapt"]["296.15"]["Bcl"],
                   OLD_H[g]["%s|%s" % (met, bas)]["B296"])
    # full surface and its first quantum correction (He, Ar)
    if g in ("He", "Ar"):
        if g == "He":
            Sf, r0, about_N, C6 = (Surface(os.path.join(D3, "gubbels_rho111405.txt")), 1.9099, False,
                                   G5["v00"]["rho0"]["C6"] * EHA6)
        else:
            Sf, r0, about_N, C6 = S, 1.9204, True, C6_PUB[g] * EHA6
        Bc, Cc, dN = top(r0)
        d = dN if about_N else 0.0
        K = KF / mu(g)
        Rmax = min(Sf.R[-1] - d - 0.01, 25.0)
        R = np.arange(Sf.R[0] + d + 0.01, Rmax, 0.01)
        F = field(surf_fun(Sf, d), R)
        o["full"] = {KEY(T): evaluate(F, R, T, K, Bc, Cc, C6) for T in TALL}
        for T in ("238.15", "296.15"):
            new = o["full"][T]["Bcl_an"] + o["full"][T]["total"]
            ref = OLD_A[g]["res"][T]["Bcl_an"] + OLD_A[g]["res"][T]["total"]
            ALLOK &= check("%s full surface + B_an(1) %s" % (g, T), new, ref)
    json.dump(OUT, open(os.path.join(D3, "p6_b12_exp.json"), "w"), indent=1)

print("all checks passed" if ALLOK else "SOME CHECKS FAILED")
for g, sets in EXP.items():
    for name, e in sets.items():
        rows = []
        for T, b, s in zip(e["T"], e["B"], e["err"]):
            fu = OUT[g]["full"][KEY(T)]
            calc = fu["Bcl_an"] + fu["total"]
            rows.append("%.2f: exp %.1f+-%.1f, full %.2f (diff %.1f)" % (T, b, s, calc, b - calc))
        print("%s %s: %s" % (g, name, "; ".join(rows)))
print("done (%.0f s)" % (time.time() - t0))
