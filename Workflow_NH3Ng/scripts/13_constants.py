#!/usr/bin/env python3
"""13_constants.py -- spectroscopic constants from the DVR levels (script 12).

1. The five constants from the corrected formulas (Maple 02), with the levels at full precision:
   a) with the potential of the LEVEL inputs (compared with Table 4 of the article, which used 4 decimals);
   b) with the curated isotropic mean (spline).
2. What the truncated series predicts for the levels that were not used (v >= 4): the error grows toward
   the threshold -- in a shallow well the constants are effective parameters, not the converged Dunham series.
3. Harmonic we from the curvature (sqrt(V''/mu)) x we from the levels.
4. Near the threshold: LeRoy-Bernstein for -C6/R^6, (-E_v)^(1/3) linear in v; v_D and recovered C6.
Usage (from the Workflow_NH3Ng folder):  python scripts/13_constants.py > output/13_constants.txt
"""
import json
import os

import numpy as np

from _harness import (spline_mean, DATA, GASES, HB2, MEV_CM, control, reduced_mass, note, rel, summary, section,
                      title, check)
import potentials as P
import rovib

with open(os.path.join(DATA, "fits.json")) as f:
    FT = json.load(f)
with open(os.path.join(DATA, "levels.json")) as f:
    NV = json.load(f)
TAB5 = {"Ar": (0.0722, 4.101, 39.0785, 0.0073, -0.0006), "Kr": (0.0295, 3.0794, 38.4441, 0.0046, -0.0003)}
LEVEL_IN = {"Ar": (106.318571, 3.865386, 8.566744), "Kr": (133.679876, 3.9782188, 8.2091389)}


def constants(E0, E1):
    d1, d2, d3 = E0[1] - E0[0], E0[2] - E0[0], E0[3] - E0[0]
    D1, D2 = E1[1] - E1[0], E1[2] - E1[0]
    weye = (3 * d1 - 3 * d2 + d3) / 6
    wexe = (13 * d1 - 11 * d2 + 3 * d3) / 4
    we = (141 * d1 - 93 * d2 + 23 * d3) / 24
    ae = (-12 * D1 + 4 * D2 + 4 * we - 23 * weye) / 8
    ge = (-2 * D1 + D2 + 2 * wexe - 9 * weye) / 4
    Be = (E1[0] - E0[0]) / 2 + ae / 2 - ge / 4
    return we, wexe, weye, ae, ge, Be


def G(v, we, wexe, weye):
    u = np.asarray(v) + 0.5
    return we * u - wexe * u**2 + weye * u**3


title("13 - SPECTROSCOPIC CONSTANTS FROM THE DVR LEVELS")

section("1a. Potential of the LEVEL inputs, DVR levels at full precision x Table 4 of the article")
names = ("weye", "wexe", "we", "alfa_e", "gama_e")
for g in ("Ar", "Kr"):
    V = P.ILJ(*LEVEL_IN[g])
    mu = reduced_mass(g)
    E0 = rovib.levels_J(V, mu, 2.6, 90.0, 2400, 0)
    E1 = rovib.levels_J(V, mu, 2.6, 90.0, 2400, 1)
    c = constants(E0, E1)
    print("  %s: weye = %.6f  wexe = %.6f  we = %.6f  alfa_e = %.6f  gama_e = %.6f  Be = %.6f" %
          ((g, c[2], c[1], c[0], c[3], c[4], c[5])))
    print("      Table 4:  weye = %.4f  wexe = %.4f  we = %.4f  alfa_e = %.4f  gama_e = %.4f" % TAB5[g])
    mine = (c[2], c[1], c[0], c[3], c[4])
    tol = (1.2e-4, 9e-4, 7.4e-4, 3.5e-4, 1.5e-4)          # rounding bounds from Maple 02
    check("%s: constants from exact levels fall within the rounding bounds of Table 4" % g,
          all(abs(a - b) <= t for a, b, t in zip(mine, TAB5[g], tol)),
          ", ".join("%s %+.1e" % (n, a - b) for n, a, b in zip(names, mine, TAB5[g])))

section("1b. Curated isotropic mean (spline), levels for all J from script 12")
CONST = {}
for g in GASES:
    lv = {int(J): np.array(e) for J, e in NV["levels"][g]["spline"].items()}
    n0 = len(lv[0])
    if n0 < 4:
        print("  %s: %d bound vibrational level(s) at J = 0: the 4-level formulas do not apply"
              " (the article's criterion)" % (g, n0))
        B0 = (lv[1][0] - lv[0][0]) / 2 if 1 in lv else float("nan")
        print("      B0 = [E(0,1) - E(0,0)]/2 = %.5f cm^-1" % B0)
        CONST[g] = {"n0": n0, "B0": B0}
        continue
    c = constants(lv[0], lv[1])
    CONST[g] = dict(zip(("we", "wexe", "weye", "alfae", "gamae", "Be"), c))
    CONST[g]["n0"] = n0
    print("  %s: we = %.5f  wexe = %.5f  weye = %.5f  alfa_e = %.6f  gama_e = %.6f  Be = %.6f  (%d levels at J=0)"
          % (g, c[0], c[1], c[2], c[3], c[4], c[5], n0))

section("2. What the constants predict for the levels that were not used (v >= 4)")
for g in ("Ar", "Kr"):
    lv = {int(J): np.array(e) for J, e in NV["levels"][g]["spline"].items()}
    c = CONST[g]
    v = np.arange(len(lv[0]))
    Gp = G(v, c["we"], c["wexe"], c["weye"]) - G(0, c["we"], c["wexe"], c["weye"]) + lv[0][0]
    dev = Gp - lv[0]
    print("  %s: E(v,0) DVR   %s" % (g, " ".join("%9.3f" % x for x in lv[0])))
    print("      series - DVR %s" % " ".join("%9.3f" % x for x in dev))
    check("%s: exact at the 4 levels used (|deviation| < 1e-9)" % g, np.max(np.abs(dev[:4])) < 1e-9)
    check("%s: series error at the last bound level > 1 cm^-1 (the series does not represent the rise to the threshold)" % g,
          abs(dev[-1]) > 1.0, "%.2f cm^-1" % dev[-1])
    # first local maximum of G(u): G'(u) = we - 2 wexe u + 3 weye u^2 = 0 (smaller root)
    disc = c["wexe"] ** 2 - 3 * c["weye"] * c["we"]
    umax = (c["wexe"] - np.sqrt(disc)) / (3 * c["weye"]) if disc > 0 else np.inf
    Etop = lv[0][0] + G(umax - 0.5, c["we"], c["wexe"], c["weye"]) - G(0, c["we"], c["wexe"], c["weye"])
    print("      the cubic series reaches its first maximum at v = %.2f, with E = %+.2f cm^-1, and then decreases:"
          " the real threshold is E = 0" % (umax - 0.5, Etop))
    check("%s: the series does not reach the threshold -- its maximum lies below E = 0" % g, Etop < 0, "%.2f cm^-1" % Etop)

section("3. Harmonic we (curvature) x we from the levels")
for g in GASES:
    a = FT["gases"][g]
    sp = spline_mean(a)
    Rm, Vm = sp.minimum(a["R"][0], a["R"][-1])
    k = float(sp.d2(np.array([Rm]))[0])
    mu = reduced_mass(g)
    we_h = np.sqrt(2 * HB2 / mu * k)          # hbar we = sqrt(2 K V''), K = hbar^2/2mu in cm^-1 A^2
    lv0 = np.array(NV["levels"][g]["spline"]["0"])
    txt = "  %s: V''(Rm) = %.2f cm^-1/A^2 ; harmonic we = %.3f cm^-1" % (g, k, we_h)
    if "we" in CONST[g]:
        txt += " ; we (4 levels) = %.3f ; ratio = %.3f" % (CONST[g]["we"], we_h / CONST[g]["we"])
    if len(lv0) > 1:
        txt += " ; E(1)-E(0) = %.3f (%.2f of the harmonic)" % (lv0[1] - lv0[0], (lv0[1] - lv0[0]) / we_h)
    print(txt)
    CONST[g]["we_harm"] = we_h
    if g in ("Ar", "Kr"):
        check("%s: we from the first 4 levels = harmonic we from the curvature to 1 %%" % g,
              abs(we_h / CONST[g]["we"] - 1) < 0.01, "ratio %.4f" % (we_h / CONST[g]["we"]))
        check("%s: the first quantum E(1)-E(0) lies more than 15 %% below the harmonic one (anharmonicity in wexe)" % g,
              (lv0[1] - lv0[0]) < 0.85 * we_h)
lvNe = NV["levels"]["Ne"]["spline"]["0"]
note("For Ne the %d levels of J = 0 are all the bound ones, and the last lies %.3f cm^-1 below the threshold: the 'we' of the"
     % (len(lvNe), -lvNe[-1]))
note("4-level formula is no longer the harmonic frequency (ratio above). For Ar and Kr the first 4 levels are the bottom of the well.")

section("4. Near the threshold: LeRoy-Bernstein, (-E_v)^(1/3) = A (v_D - v) for a -C6/R^6 tail")
for g in ("Ar", "Kr"):
    lv = {int(J): np.array(e) for J, e in NV["levels"][g]["spline"].items()}
    E = lv[0]
    v = np.arange(len(E))
    sel = v >= len(E) - 3
    pf = np.polyfit(v[sel], (-E[sel]) ** (1 / 3), 1)
    vD = -pf[1] / pf[0]
    mu = reduced_mass(g)
    K = HB2 / mu
    # classical period in the -Cn/R^n tail => (-E)^((n-2)/2n) = (n-2) sqrt(pi) G(1+1/n)/G(1/2+1/n) sqrt(K) Cn^(-1/n) (vD - v)
    from math import gamma, pi, sqrt
    H6 = 4 * sqrt(pi) * gamma(1 + 1 / 6) / gamma(1 / 2 + 1 / 6)          # n = 6
    C6_lb = (H6 * np.sqrt(K) / (-pf[0])) ** 6
    C6_sp = FT["gases"][g]["C6_meVA6"] * MEV_CM
    print("  %s: last 3 levels: v_D = %.3f ; slope -> C6(LeRoy-Bernstein) = %.3e cm^-1 A^6 ;"
          " C6 of the SAPT tail = %.3e" % (g, vD, C6_lb, C6_sp))
    CONST[g]["vD"] = vD
    check("%s: v_D between the last bound level and the next one (%d < v_D < %d)" % (g, len(E) - 1, len(E)),
          len(E) - 1 < vD < len(E))
    check("%s: C6 recovered from the levels by the Le Roy-Bernstein formula to 20 %% of the C6 of the SAPT tail" % g,
          abs(C6_lb / C6_sp - 1) < 0.20, "ratio %.2f" % (C6_lb / C6_sp))
note("The student's LEVEL prints v_D = 6.361 for Ar (ALF, N-D theory), with the ILJ of the input, not with the spline.")

with open(os.path.join(DATA, "constants.json"), "w") as f:
    json.dump(CONST, f, indent=1)
summary()
