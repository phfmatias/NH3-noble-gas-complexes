#!/usr/bin/env python3
"""12_levels.py -- rovibrational levels E(v,J) of the four complexes by DVR (DVRKing/rovib.py).

1. DVR x the student's LEVEL, with the SAME ILJ parameters as the LEVEL inputs (fort.7, 4 decimals):
   the cross-validation that the publication plan asks for ("levels of our DVR vs LEVEL").
2. DVR convergence (grid and box) for the shallowest levels.
3. Levels for all J on the isotropic means (script 11): ILJ, Ryd6, spline and the Legendre V0.
4. Quasibound levels (E > 0 below the centrifugal barrier): positions and widths from the time delay
   (absolute phase) and from WKB (Bohr-Sommerfeld + Gamow), lifetimes.
5. Writes data/levels.json.

Energies in cm^-1 (zero at the dissociation limit), R in angstrom, masses in u.
Usage (from the Workflow_NH3Ng folder):  python scripts/12_levels.py > output/12_levels.txt
"""
import json
import os
import time

import numpy as np

from _harness import (spline_mean, DATA, GASES, MEV_CM, control, reduced_mass, note, summary, section, title,
                      check)
import scattering
import potentials as P
import rovib

RMIN, RMAX, NPTS = 2.2, 60.0, 1610   # 2.2 A: for He, with the ILJ wall, V(2.6 A) is only 785 cm^-1
HBAR_CM_PS = 5.308837458876       # hbar in cm^-1 ps: tau(ps) = 5.3088 / Gamma(cm^-1)

with open(os.path.join(DATA, "fits.json")) as f:
    FT = json.load(f)

title("12 - ROVIBRATIONAL LEVELS BY DVR FOR ALL J, AND THE QUASIBOUND LEVELS")

# ------------------------------------------------------------------ 1. DVR x LEVEL
section("1. DVR (DVRKing) x LEVEL (student) with the ILJ parameters of the LEVEL inputs")
level_in = {"He": (16.27853717, 3.72957628, 8.73186421), "Ne": (40.10561, 3.68378, 9.430577),
            "Ar": (106.318571, 3.865386, 8.566744), "Kr": (133.679876, 3.9782188, 8.2091389)}
level_out = {"He": ([-3.7641], [-3.2563]),
             "Ne": ([-26.4386, -8.7024, -1.2816], [-26.1956, -8.5169, -1.1712]),
             "Ar": ([-87.8202, -56.7090, -33.1499, -16.7096, -6.6310, -1.6679, -0.1112],
                    [-87.6391, -56.5450, -33.0055, -16.5879, -6.5359, -1.6038, -0.0835]),
             "Kr": ([-115.2243, -82.8432, -56.3558, -35.5854, -20.2492, -9.8820, -3.7557, -0.8708, -0.0418],
                    [-115.0787, -82.7081, -56.2322, -35.4747, -20.1532, -9.8027, -3.6952, -0.8315, -0.0269])}
for g in GASES:
    D, Re, b = level_in[g]
    V = P.ILJ(D, Re, b)
    mu = reduced_mass(g)
    e0 = rovib.levels_J(V, mu, RMIN, 90.0, 2400, 0)
    e1 = rovib.levels_J(V, mu, RMIN, 90.0, 2400, 1)
    L0, L1 = level_out[g]
    n0 = min(len(e0), len(L0))
    n1 = min(len(e1), len(L1))
    d0 = np.max(np.abs(e0[:n0] - np.array(L0[:n0])))
    d1 = np.max(np.abs(e1[:n1] - np.array(L1[:n1])))
    print("  %s (mu = %.6f u): J=0 DVR %s" % (g, mu, " ".join("%.4f" % x for x in e0)))
    print("     LEVEL J=0         %s" % " ".join("%.4f" % x for x in L0))
    print("     LEVEL J=1         %s" % " ".join("%.4f" % x for x in L1))
    print("     max|DVR - LEVEL|: J=0 %.1e, J=1 %.1e cm^-1 (LEVEL printed with 4 decimals); levels: J=0 %d/%d, J=1 %d/%d"
          % (d0, d1, len(e0), len(L0), len(e1), len(L1)))
    if g in ("Ar", "Kr"):
        check("%s: DVR reproduces the student's LEVEL to 1e-4 cm^-1 (the rounding of fort.7), J = 0 and 1" % g,
              d0 <= 1.0e-4 + 1e-9 and d1 <= 1.0e-4 + 1e-9 and len(e0) == len(L0))
    else:
        # LEVEL input for He and Ne: RMIN = 3.15 A and RMAX = 20 A ("0.008d0 3.15 20. 1.d-6")
        e0w = rovib.levels_J(V, mu, 3.15, 20.0, int((20.0 - 3.15) / 0.025), 0)
        e1w = rovib.levels_J(V, mu, 3.15, 20.0, int((20.0 - 3.15) / 0.025), 1)
        dw = max(np.max(np.abs(e0w - np.array(L0))), np.max(np.abs(e1w - np.array(L1))))
        Vw = float(V(np.array([3.15]))[0])
        print("     with the student's LEVEL grid (RMIN = 3.15 A, RMAX = 20 A): J=0 %s ; max|DVR - LEVEL| = %.1e ;"
              " V(3.15 A) = %.1f cm^-1" % (" ".join("%.4f" % x for x in e0w), dw, Vw))
        print("     with the LEVEL grid: J=1 %s ; E(0,1) - E(0,0) = %.4f cm^-1 (LEVEL: %.4f)"
              % (" ".join("%.4f" % x for x in e1w), e1w[0] - e0w[0], L1[0] - L0[0]))
        control("%s: with the correct grid the DVR does NOT reproduce LEVEL (difference > 0.1 cm^-1)" % g, d0 > 0.1,
                "%.3f cm^-1" % d0)
        check("%s: with RMIN = 3.15 A (hard wall where V = %.0f cm^-1) the DVR reproduces LEVEL in all decimals"
              % (g, Vw), dw <= 1.0e-4 + 1e-9, "%.1e" % dw)
        note("%s: the student's LEVEL truncated the grid inside the region the wave function occupies: the level rises %.3f cm^-1"
             % (g, e0w[0] - e0[0]))
    if len(e1) != len(L1) and g == "Kr":
        note("%s: LEVEL's fort.7 lists %d levels at J=1, the DVR finds %d (LEVEL for Kr only printed up to v=4)."
             % (g, len(L1), len(e1)))

# ------------------------------------------------------------------ 2. convergence
section("2. DVR convergence: grid (N) and box (Rmax) for the shallowest level of J = 0")
for g in GASES:
    eps, Rm, b = FT["gases"][g]["ILJ"]
    V = P.ILJ(eps * MEV_CM, Rm, b)
    mu = reduced_mass(g)
    ref = rovib.levels_J(V, mu, RMIN, 120.0, 4200, 0)
    prod = rovib.levels_J(V, mu, RMIN, RMAX, NPTS, 0)
    short = rovib.levels_J(V, mu, RMIN, 25.0, 700, 0)
    dp = (np.max(np.abs(prod[:-1] - ref[:-1])) if len(ref) > 1 else 0.0) if len(prod) == len(ref) else np.inf
    dt = abs(prod[-1] - ref[-1]) if len(prod) == len(ref) else np.inf
    # below 1e-10 cm^-1 the difference is rounding noise (it varies from run to run): print the bound
    dps = "< 1e-10" if dp < 1e-10 else "%.1e" % dp
    print("  %s: %d levels; shallowest = %.6f cm^-1; |production (Rmax=%g, N=%d) - reference (120 A, 4200)|: %s"
          " (others), %.1e (shallowest)" % (g, len(ref), ref[-1], RMAX, NPTS, dps, dt))
    check("%s: the production grid converges the levels (except the shallowest) to 1e-6 cm^-1 and the shallowest to 1 %% of its binding"
          % g, (len(ref) == 1 or dp < 1e-6) and dt < 0.01 * abs(ref[-1]) + 1e-7, "%.1e ; %.1e" % (dp, dt))
    if len(short) == len(ref):
        dc = abs(short[-1] - ref[-1])
        print("     short box (25 A): shallowest level off by %.1e cm^-1" % dc)

# ------------------------------------------------------------------ 3. levels for all J
section("3. Levels for all J for the isotropic means (script 11)")
LEV = {}
for g in GASES:
    a = FT["gases"][g]
    mu = reduced_mass(g)
    pots = {"ILJ": P.ILJ(a["ILJ"][0] * MEV_CM, a["ILJ"][1], a["ILJ"][2]),
            "Ryd6": P.Ryd6(a["Ryd6"][0] * MEV_CM, a["Ryd6"][1], a["Ryd6"][2:]),
            "spline": spline_mean(a),
            "V0_Legendre": P.ILJ(a["ILJ_V0"][0] * MEV_CM, a["ILJ_V0"][1], a["ILJ_V0"][2])}
    LEV[g] = {}
    t0 = time.time()
    for name, V in pots.items():
        lv = rovib.all_levels(V, mu, RMIN, RMAX, NPTS)
        n, gdeg, Jm, vm = rovib.count(lv)
        LEV[g][name] = {str(J): list(map(float, e)) for J, e in lv.items()}
        print("  %s %-11s: %2d vibrational levels at J=0; max bound J = %3d; %5d (v,J) states, %7d with (2J+1);"
              " E(0,0) = %.4f, E(0,1)-E(0,0) = %.5f cm^-1"
              % (g, name, len(lv[0]), Jm, n, gdeg, lv[0][0], lv[1][0] - lv[0][0] if 1 in lv else float("nan")))
    print("     (%.0f s)" % (time.time() - t0))
    e_i, e_s = np.array(LEV[g]["ILJ"]["0"]), np.array(LEV[g]["spline"]["0"])
    e_r = np.array(LEV[g]["Ryd6"]["0"])
    n = min(len(e_i), len(e_s), len(e_r))
    print("     J=0, spline: %s" % " ".join("%.3f" % x for x in e_s))
    print("     J=0, ILJ - spline: %s ; Ryd6 - spline: %s" % (
        " ".join("%+.3f" % x for x in (e_i[:n] - e_s[:n])), " ".join("%+.3f" % x for x in (e_r[:n] - e_s[:n]))))
    check("%s: ILJ and spline (both with a -C6/R^6 tail) give the same number of vibrational levels at J = 0" % g,
          len(e_i) == len(e_s), "ILJ %d, spline %d, Ryd6 %d" % (len(e_i), len(e_s), len(e_r)))
    if len(e_r) < len(e_s):
        note("%s: Ryd6 (exponential tail) loses the shallowest level, bound by %.4f cm^-1 in the spline." % (g, -e_s[-1]))
    check("%s: Ryd6 and spline agree on the ground level to 0.5 %% of the well (Ryd6 fits the points to 1e-2 meV)" % g,
          abs(e_r[0] - e_s[0]) < 0.005 * a["spline_min"][1] * MEV_CM, "%.3f cm^-1" % (e_r[0] - e_s[0]))
nlev = {g: len(LEV[g]["spline"]["0"]) for g in GASES}
check("number of vibrational levels grows from 1 (He) to 9 (Kr), as in the article",
      nlev["He"] == 1 and nlev["Kr"] == 9, str(nlev))

# ------------------------------------------------------------------ 4. quasibound
section("4. Quasibound levels: E > 0 behind the centrifugal barrier (potential: spline of the mean)")
QB = {}
for g in GASES:
    a = FT["gases"][g]
    mu = reduced_mass(g)
    V = spline_mean(a)
    K = rovib.kinetic_factor(mu)
    lv = {int(J): np.array(e) for J, e in LEV[g]["spline"].items()}
    Jmax_b = max(lv)
    entries = []
    t0 = time.time()
    J = 1
    while True:
        bar = rovib.effective_barrier(V, mu, J, RMIN, 40.0)
        if bar is None:
            J += 1
            if J > Jmax_b + 60:
                break
            continue
        Rt, Vt = bar
        wkb = scattering.wkb_resonances(V, mu, J, RMIN, 40.0)
        if not wkb and J > Jmax_b + 5:
            break
        phases = scattering.resonance_scan(V, mu, J, 1e-6, Vt * 0.999, RMIN, 40.0, 0.004, npts=300)
        # one-to-one matching: each phase resonance goes to the nearest WKB level (window of 10 % of the
        # barrier or 5 widths); a WKB level right at the top cannot inherit the resonance of another v
        pairs = sorted(((abs(x[0] - Ew), iw, ip) for iw, (v, Ew, Gw) in enumerate(wkb)
                        for ip, x in enumerate(phases) if abs(x[0] - Ew) < max(0.1 * Vt, 5 * Gw)))
        match, used = {}, set()
        for _, iw, ip in pairs:
            if iw not in match and ip not in used:
                match[iw] = ip
                used.add(ip)
        for iw, (v, Ew, Gw) in enumerate(wkb):
            Ep, Gp, res = phases[match[iw]] if iw in match else (np.nan, np.nan, False)
            entries.append((J, v, Ew, Gw, Ep, Gp, res, Vt, Gp if res else Gw))
        J += 1
    QB[g] = entries
    print("  %s: %d quasibound levels (J from %d to %d)" % (g, len(entries), min(x[0] for x in entries) if entries else -1,
          max(x[0] for x in entries) if entries else -1))
    print("      (time: %.0f s)" % (time.time() - t0))
    for (J, v, Ew, Gw, Ep, Gp, res, Vt, Gb) in entries[:: max(1, len(entries) // 8)]:
        print("     J=%3d v=%d  barrier %.3f | WKB: E = %.4f, Gamma = %.2e | phase: E = %.4f, Gamma = %.2e %s | tau = %.2e ps"
              % (J, v, Vt, Ew, Gw, Ep, Gp, "" if res else "(<= resolution)", HBAR_CM_PS / Gb))
    ok = [x for x in entries if x[6] and x[3] > 1e-8 and x[5] > 0]
    if ok:
        dE = max(abs(x[2] - x[4]) / max(x[7], 1e-9) for x in ok)
        rG = [np.log10(x[3] / x[5]) for x in ok]
        print("     resolved by the phase: %d ; max |E_WKB - E_phase|/barrier = %.3f ; log10(G_WKB/G_phase): %.2f to %.2f"
              % (len(ok), dE, min(rG), max(rG)))
        check("%s: WKB and phase agree on the position of the resolved quasibound levels (|dE| < 10 %% of the barrier)" % g, dE < 0.10)
        if max(len(e) for e in lv.values()) > 1:
            check("%s: and on the width within a factor of 3 (WKB is approximate near the barrier top)" % g,
                  max(abs(r) for r in rG) < np.log10(3.0), "%.2f to %.2f" % (min(rG), max(rG)))
        else:
            note("%s: with only one bound vibrational level, the WKB width differs from the phase one by a factor of %.1f;"
                 " the phase one is used" % (g, 10 ** max(abs(r) for r in rG)))
note("Long-lived quasibound levels (Gamma << kT/h) count as complexes at equilibrium: script 14 measures their weight.")

# ------------------------------------------------------------------ 5. write
section("5. Writing data/levels.json")
with open(os.path.join(DATA, "levels.json"), "w") as f:
    json.dump({"grid": [RMIN, RMAX, NPTS], "levels": LEV,
               "quasibound": {g: [list(map(float, x[:6])) + [bool(x[6]), float(x[7]), float(x[8])]
                              for x in QB[g]] for g in GASES},
               "quasibound_columns": ["J", "v", "E_WKB", "G_WKB", "E_phase", "G_phase", "resolved",
                                      "barrier", "G_best"]}, f)
check("data/levels.json written", True)
summary()
