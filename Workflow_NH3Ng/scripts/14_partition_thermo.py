#!/usr/bin/env python3
"""14_partition_thermo.py -- partition function of the complex and thermodynamics of NH3 + Ng <=> NH3-Ng.

1. q(T) by direct sum over the bound DVR levels (script 12), K (p0 = 1 bar), dG0, dH0,
   dS0, dCp0 (DVRKing/complexation.py, formulas of Maple 04); sensitivity to the potential.
2. Quasibound states: how much they weigh in q.
3. Vibrational populations (Figure 8 of the article: "~40 % in the ground state at 90 K").
4. Negative case: the closed forms of the spreadsheet (Q1-Q7) with the constants of Table 4 against the direct
   sum, and the sum without (2J+1) of the printed eq. 18.
5. Figure 9 of the article (dG at 1e-3 mbar): what we compute and which hypotheses reproduce it.
6. Complexed fraction at equilibrium.
Usage (from the Workflow_NH3Ng folder):  python scripts/14_partition_thermo.py > output/14_partition_thermo.txt
"""
import csv
import json
import os

import numpy as np

from _harness import (C2, DATA, RAW_DATA, GASES, MEV_CM, RGAS, control, reduced_mass, note, rel, summary,
                      section, title, check)
import complexation as CX

with open(os.path.join(DATA, "levels.json")) as f:
    LV = json.load(f)
with open(os.path.join(DATA, "fits.json")) as f:
    FT = json.load(f)
TAB5 = {"Ar": dict(weye=0.0722, wexe=4.101, we=39.0785, alfae=0.0073, gamae=-0.0006),
        "Kr": dict(weye=0.0295, wexe=3.0794, we=38.4441, alfae=0.0046, gamae=-0.0003)}
TREL = (30.0, 90.0, 150.0, 200.0, 298.15)
HBAR_CM_PS = 5.308837458876


def levels(g, pot="spline"):
    return {int(J): np.array(e) for J, e in LV["levels"][g][pot].items()}


title("14 - PARTITION FUNCTION AND THERMODYNAMICS OF COMPLEXATION NH3 + Ng <=> NH3-Ng")

# ------------------------------------------------------------------ 1
section("1. Direct sum over the bound states (spline of the mean); K with p0 = 1 bar")
THERMO = {}
for g in GASES:
    mu = reduced_mass(g)
    lv = levels(g)
    A = CX.association(lv, np.array(TREL), mu)
    THERMO[g] = A
    print("  %s (mu = %.4f u; %d bound states):" % (g, mu, sum(len(e) for e in lv.values())))
    print("     %8s %12s %12s %10s %10s %10s %10s %10s" % ("T (K)", "q", "K", "dG0", "dH0", "dS0", "dCp0", "<E>"))
    for i, T in enumerate(TREL):
        print("     %8.2f %12.4e %12.4e %10.4f %10.4f %10.3f %10.3f %10.3f"
              % (T, A["q"][i], A["K"][i], A["dG0"][i], A["dH0"][i], A["dS0"][i], A["dCp0"][i], A["Emean"][i]))
    # internal checks: Gibbs-Helmholtz by finite difference
    Tt = np.array([89.99, 90.0, 90.01])
    At = CX.association(lv, Tt, mu)
    dGdT = (At["dG0"][2] - At["dG0"][0]) / 0.02
    check("%s: dS0 = -d(dG0)/dT (centered finite difference at 90 K, step 0.01 K; criterion 1e-3 J/(mol K))" % g, abs(-dGdT * 1000 - At["dS0"][1]) < 1e-3,
          "%.5f x %.5f J/(mol K)" % (-dGdT * 1000, At["dS0"][1]))
    Kpref = 38.540419 * A["q"][1] / (mu**1.5 * 90.0**2.5)
    check("%s: K = 38.540 q/(mu^1.5 T^2.5) (the closed formula of Maple 04)" % g, rel(Kpref, A["K"][1]) < 1e-6)
    # temperature at which dG0 = 0 (K = 1 at 1 bar), by bisection in 5-300 K
    f = lambda t: CX.association(lv, np.array([t]), mu)["dG0"][0]
    if f(5.0) < 0 < f(300.0):
        lo_, hi_ = 5.0, 300.0
        for _ in range(60):
            md = 0.5 * (lo_ + hi_)
            lo_, hi_ = (md, hi_) if f(md) < 0 else (lo_, md)
        Tx = 0.5 * (lo_ + hi_)
        print("     dG0 = 0 (K = 1 at 1 bar) at T = %.2f K" % Tx)
        THERMO[g]["T_dG0_zero"] = Tx
    # the same with the standard state c0 = 1 mol/L: K_c in L/mol = K_c[A^3] 1e-27 N_A
    fc = lambda t: CX.association(lv, np.array([t]), mu)["Kc"][0] * 1e-27 * 6.02214076e23 - 1.0
    if fc(5.0) > 0 > fc(300.0):
        lo_, hi_ = 5.0, 300.0
        for _ in range(60):
            md = 0.5 * (lo_ + hi_)
            lo_, hi_ = (md, hi_) if fc(md) > 0 else (lo_, md)
        print("     with c0 = 1 mol/L instead of p0 = 1 bar: dG0 = 0 at T = %.2f K" % (0.5 * (lo_ + hi_)))
    else:
        print("     dG0 > 0 from 5 to 300 K")
        THERMO[g]["T_dG0_zero"] = None
    if g in ("Ar", "Kr"):
        check("%s: dG0 < 0 at 30 K and > 0 at 90 K (the sign changes; the complex is favorable at 1 bar at low T)" % g,
              A["dG0"][0] < 0 < A["dG0"][1])
    else:
        check("%s: dG0 > 0 over the whole range 30-298 K (K < 1 at 1 bar)" % g, np.all(A["dG0"] > 0))
section("1b. Sensitivity to the isotropic potential (T = 90 K): dG0 and dH0 in kJ/mol")
for g in GASES:
    mu = reduced_mass(g)
    out = []
    for pot in ("spline", "ILJ", "Ryd6", "V0_Legendre"):
        A = CX.association(levels(g, pot), np.array([90.0]), mu)
        out.append("%s dG0 = %.4f dH0 = %.4f" % (pot, A["dG0"][0], A["dH0"][0]))
    print("  %s: %s" % (g, " | ".join(out)))
# the wall below the first point (3.2 A for He and Ne): the reference one (ILJ, validated by the aTZ/aQZ points;
# script 15) against the exponential that matches value and slope at the first point
import potentials as P
import rovib
with open(os.path.join(DATA, "fits.json")) as f:
    FT = json.load(f)
for g in ("He", "Ne"):
    a = FT["gases"][g]
    mu = reduced_mass(g)
    spe = P.Spline(np.array(a["R"]), np.array(a["E"]) * MEV_CM)
    lve = rovib.all_levels(spe, mu, 2.2, 60.0, 1610)
    A0 = CX.association(levels(g), np.array([90.0]), mu)
    Ae = CX.association(lve, np.array([90.0]), mu)
    n0, ne = sum(len(e) for e in levels(g).values()), sum(len(e) for e in lve.values())
    print("  %s, ILJ wall (reference) x exponential below %.2f A: states %d x %d ; E(0,0) %.3f x %.3f cm^-1 ;"
          " K(90 K) %.4e x %.4e (%+.1f %%) ; dG0 %.4f x %.4f kJ/mol"
          % (g, a["R"][0], n0, ne, levels(g)[0][0], lve[0][0], A0["K"][0], Ae["K"][0],
             100 * (Ae["K"][0] / A0["K"][0] - 1), A0["dG0"][0], Ae["dG0"][0]))
    check("%s: the choice of wall changes dG0(90 K) by less than 0.1 kJ/mol" % g, abs(Ae["dG0"][0] - A0["dG0"][0]) < 0.1,
          "%+.4f" % (Ae["dG0"][0] - A0["dG0"][0]))

# ------------------------------------------------------------------ 2
section("2. Quasibound states (script 12): weight in q, all or only the long-lived ones (tau > 10 ps; tau > 1 ns)")
for g in GASES:
    qb = LV["quasibound"][g]
    lv = levels(g)
    for T in (30.0, 90.0, 200.0):
        qbnd = CX.partition(lv, T)[0][0]
        Eq = lambda x: x[4] if x[6] else x[2]          # position from the phase when resolved, otherwise WKB
        q_all = sum((2 * x[0] + 1) * np.exp(-C2 * Eq(x) / T) for x in qb)
        l10 = sum((2 * x[0] + 1) * np.exp(-C2 * Eq(x) / T) for x in qb if HBAR_CM_PS / x[8] > 10.0)
        l1n = sum((2 * x[0] + 1) * np.exp(-C2 * Eq(x) / T) for x in qb if HBAR_CM_PS / x[8] > 1000.0)
        print("  %s T = %5.1f K: q_bnd = %.4e ; q_quasi: all %.1f %% ; tau > 10 ps %.1f %% ; tau > 1 ns %.1f %% (of q_bnd)"
              % (g, T, qbnd, 100 * q_all / qbnd, 100 * l10 / qbnd, 100 * l1n / qbnd))
note("The quasibound states are discrete states above E = 0 and below the barrier; the quantum B(T) counts them in the phases.")

# ------------------------------------------------------------------ 3
section("3. Vibrational populations (Figure 8 of the article)")
for g in ("Ar", "Kr"):
    lv = levels(g)
    for T in (30.0, 90.0, 150.0):
        pv = CX.populations(lv, T, by="v")
        e0 = lv[0]
        w0 = np.exp(-C2 * e0 / T)
        pj0 = w0 / w0.sum()
        print("  %s T = %5.1f K: all J: %s | only J = 0: %s" % (g, T, " ".join("%.3f" % pv[k] for k in sorted(pv)),
                                                              " ".join("%.3f" % x for x in pj0)))
    pv90 = CX.populations(lv, 90.0, by="v")
    check("%s: at 90 K the ground-state population (summing over J) lies between 25 and 55 %% (the article says ~40 %%)" % g,
          0.25 < pv90[0] < 0.55, "%.3f" % pv90[0])

# ------------------------------------------------------------------ 4
section("4. Negative case: closed forms (Q1-Q7) and the sum without (2J+1), against the direct sum")
for g in ("Ar", "Kr"):
    lv = levels(g)
    E00 = lv[0][0]
    c = dict(TAB5[g])
    c["Be"] = (lv[1][0] - lv[0][0]) / 2 + c["alfae"] / 2 - c["gamae"] / 4
    u = np.arange(200) + 0.5
    Gv = c["we"] * u - c["wexe"] * u**2 + c["weye"] * u**3
    D0 = -E00
    ok = (Gv - Gv[0] < D0) & np.concatenate([[True], np.diff(Gv) > 0])
    vmax = int(np.argmin(ok)) - 1
    for T in (30.0, 90.0, 200.0):
        qd = CX.partition(lv, T)[0][0] * np.exp(C2 * E00 / T)           # referred to E(0,0)
        Q = CX.closed_forms(c, np.array([T]), vmax)
        E, gg = CX._flat(lv)
        qnodeg = np.sum(np.exp(-C2 * (E - E00) / T))
        print("  %s T = %5.1f K (vmax = %d): direct sum q = %.4e ; ratio closed form/direct sum:" % (g, T, vmax, qd))
        print("      " + " ; ".join("%s %.3f" % (k.split()[0], v[0] / qd) for k, v in Q.items())
              + " ; no (2J+1): %.4f" % (qnodeg / qd))
    Q90 = CX.closed_forms(c, np.array([90.0]), vmax)
    qd90 = CX.partition(lv, 90.0)[0][0] * np.exp(C2 * E00 / 90.0)
    control("%s, 90 K: Q4 (Foglia, reference [28] of the article) does NOT reproduce the direct sum (deviation > 10 %%)" % g,
            abs(Q90["Q4 Foglia"][0] / qd90 - 1) > 0.10, "ratio %.3f" % (Q90["Q4 Foglia"][0] / qd90))
    control("%s, 90 K: the sum without (2J+1) (printed eq. 18) underestimates q by more than 10x" % g,
            qd90 / np.sum(np.exp(-C2 * (CX._flat(lv)[0] - E00) / 90.0)) > 10)
note("All the closed forms sum J up to infinity: in a shallow well this includes states above dissociation.")

# ------------------------------------------------------------------ 5
section("5. Figure 9 of the article: dG with all species at p = 1e-3 mbar = 1e-6 bar")
fig9 = {}
with open(os.path.join(DATA, "artigo_fig9.csv")) as f:
    for r in csv.DictReader(f):
        fig9.setdefault(r["serie"].split()[-1], []).append((float(r["T_K"]), float(r["dG_kJmol"])))
p = 1e-6
res = {}
for g in ("Ar", "Kr"):
    T = np.array([t for t, _ in fig9[g]])
    Gp = np.array([x for _, x in fig9[g]])
    mu = reduced_mass(g)
    lv = levels(g)
    A = CX.association(lv, T, mu)
    Gours = CX.dG_at_pressure(A["dG0"], T, p)
    res[g] = (T, Gp, Gours)
    print("  %s: T = %s" % (g, " ".join("%6.0f" % x for x in T[::4])))
    print("      article         %s" % " ".join("%6.2f" % x for x in Gp[::4]))
    print("      direct sum      %s" % " ".join("%6.2f" % x for x in Gours[::4]))
    sl_a = np.polyfit(T, Gp, 1)[0]
    sl_n = np.polyfit(T, Gours, 1)[0]
    print("      slope: article %.4f ; ours %.4f kJ/(mol K) ; mean difference %.3f kJ/mol"
          % (sl_a, sl_n, np.mean(Gp - Gours)))
    # hypotheses: (a) without (2J+1)
    E, gg = CX._flat(lv)
    qn = np.array([np.sum(np.exp(-C2 * E / t)) for t in T])
    Kn = CX.lambda3_A3(T, mu) * qn * 1e-30 * CX.P0 / (CX.KB * T)
    Gn = CX.dG_at_pressure(-RGAS * T * np.log(Kn) / 1000, T, p)
    print("      hypothesis: no (2J+1)           %s" % " ".join("%6.2f" % x for x in Gn[::4]))
    # (b) energy referred to E(0,0) (without the -D0)
    E00 = lv[0][0]
    Gz = Gours - E00 * CX.CM_KJMOL
    print("      hypothesis: zero at E(0,0)      %s" % " ".join("%6.2f" % x for x in Gz[::4]))
    # (c) standard state 1 bar (without the pressure correction)
    print("      hypothesis: dG0 (1 bar)         %s" % " ".join("%6.2f" % x for x in A["dG0"][::4]))
    # (d) q only with the levels the student computed in LEVEL: J = 0 and J = 1 (fort.7), with (2J+1)
    f7 = os.path.join(RAW_DATA, "dados_epectroscopicos", g, "fort.7")
    lv7 = {0: [], 1: []}
    for line in open(f7, encoding="latin-1"):
        c = line.split()
        if len(c) == 4 and c[0].isdigit() and c[1] in ("0", "1"):
            lv7[int(c[1])].append(float(c[2]))
    A7 = CX.association({J: np.array(e) for J, e in lv7.items()}, T, mu)
    G7 = CX.dG_at_pressure(A7["dG0"], T, p)
    print("      hypothesis: q only with J = 0 and 1 of fort.7 (%d + %d levels) %s"
          % (len(lv7[0]), len(lv7[1]), " ".join("%6.2f" % x for x in G7[::4])))
    sel = T >= 100.0
    rms7 = float(np.sqrt(np.mean((G7[sel] - Gp[sel]) ** 2)))
    print("      rms (T >= 100 K) against the article: direct sum %.2f ; no (2J+1) %.2f ; only J = 0 and 1 %.2f kJ/mol"
          % (float(np.sqrt(np.mean((Gours[sel] - Gp[sel]) ** 2))), float(np.sqrt(np.mean((Gn[sel] - Gp[sel]) ** 2))), rms7))
    check("%s: Figure 9 is reproduced to 0.5 kJ/mol (T >= 100 K) by summing q only over the LEVEL levels J = 0 and 1" % g,
          rms7 < 0.5, "rms %.2f kJ/mol" % rms7)
    res[g] = res[g] + (Gn, Gz, G7)
dA = res["Kr"][1] - res["Ar"][1]
dN = res["Kr"][2] - res["Ar"][2]
d7 = res["Kr"][5] - res["Ar"][5]
print("  dG(Kr) - dG(Ar): article %.3f to %.3f ; direct sum %.3f to %.3f ; only J = 0 and 1 %.3f to %.3f kJ/mol"
      % (dA.min(), dA.max(), dN.min(), dN.max(), d7.min(), d7.max()))
check("in the direct sum dG(Kr) - dG(Ar) varies with T more than in the article (different masses and rotors)",
      np.ptp(dN) > 10 * np.ptp(dA), "variation %.3f x %.3f kJ/mol" % (np.ptp(dN), np.ptp(dA)))
note("With q restricted to J = 0 and 1 both gases have the same truncation, and dG(Kr) - dG(Ar) hardly varies with T,"
     " as in the article.")

# ------------------------------------------------------------------ 6
section("6. Fraction of NH3 complexed at equilibrium, x = K pNg/(1 + K pNg)")
for g in GASES:
    mu = reduced_mass(g)
    lv = levels(g)
    line = []
    for T in (30.0, 90.0):
        K = CX.association(lv, np.array([T]), mu)["K"][0]
        for pb in (1e-6, 1.0, 10.0):
            line.append("T=%g K, p=%g bar: %.2e" % (T, pb, CX.fraction_complexed(K, pb)))
    print("  %s: %s" % (g, " | ".join(line)))
note("At 1e-6 bar the fraction is negligible even at 30 K: the molecular-beam complex is not an equilibrium species")
note("at that pressure; dG(p) > 0 only expresses this. It is dG0 at 1 bar that is compared between systems.")

with open(os.path.join(DATA, "thermo.json"), "w") as f:
    json.dump({g: {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in THERMO[g].items()} for g in GASES},
              f, indent=1)
summary()
