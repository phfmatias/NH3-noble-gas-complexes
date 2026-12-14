#!/usr/bin/env python3
"""15_virial.py -- cross second virial coefficient B12(T) (DVRKing/virial.py).

1. Figure 10(a) of the article redone with the same parameters and exact integration (adaptive quad):
   where the student's Gauss quadrature and Monte Carlo are right and where they are wrong.
2. The 'Pirani' values of Figure 10(b): classical isotropic ILJ with Pirani's parameters.
3. Classical B12 of the four complexes (curated means: spline, ILJ, Ryd6, Legendre V0).
4. Quantum corrections: Wigner-Kirkwood hbar^2 and hbar^4, and the exact quantum B (Beth-Uhlenbeck)
   for He and Ne (and Ar at 238 and 296 K).
5. Anisotropy: Mayer average over cos(theta) in the V0 + V1 P1 + V2 P2 model of the 3 sites.
6. Comparison with experiment (Ar, Figure 10b) and with Pirani.
7. Bound part: B_bound = -(N_A/2) K_c (script 14).
8. The article's region scheme (Gauss 6 and 10 points, tail) and the Monte Carlo, against the exact integral.
Usage (from the Workflow_NH3Ng folder):  python scripts/15_virial.py > output/15_virial.txt
"""
import csv
import json
import os
import time

import numpy as np

from _harness import (spline_mean, spline_site, C2, DATA, RAW_DATA, GASES, MEV_CM, NA, control, reduced_mass, note, rel,
                      summary, section, title, check)
import complexation as CX
import scattering
import potentials as P
import rovib
import virial as VI

with open(os.path.join(DATA, "fits.json")) as f:
    FIT = json.load(f)
with open(os.path.join(DATA, "levels.json")) as f:
    LV = json.load(f)
fig10 = {}
with open(os.path.join(DATA, "artigo_fig10.csv")) as f:
    for r in csv.DictReader(f):
        fig10.setdefault((r["painel"], r["serie"]), []).append((float(r["T_K"]), float(r["B_cm3mol"])))
TEXP = np.array([238.15, 253.15, 273.15, 296.15])
BEXP = np.array([b for _, b in sorted(fig10[("b", "Experimental")])])
TG = np.array([50.0, 75.0, 100.0, 150.0, 200.0, 238.15, 253.15, 273.15, 296.15, 400.0, 500.0, 700.0, 1000.0])
XS = {1: -1.0, 2: 1.0, 3: 0.37688}     # cos(theta) of each site (script 11)


def Bcl(V, T, C6):
    return VI.B_classical(V, T, C6=C6, Rt=40.0, lo=0.8, hi=40.0)


def series(key):
    return np.array([b for _, b in sorted(fig10[key])])


title("15 - CROSS SECOND VIRIAL COEFFICIENT B12(T)")

# ------------------------------------------------------------------ 1
section("1. Figure 10(a) (NH3-Ar) redone with exact integration and the student's parameters")
cm = MEV_CM
Ra, Ea = np.loadtxt(os.path.join(RAW_DATA, "ajustes-aug-cc-pvqz",
                                 "Ar_sapt0_aug-cc-pvqz", "medias_Ar_amonia.dat"), comments="#", unpack=True)
ilj_st = P.ILJ(13.1810776 * 8.066, 3.86538685, 8.56674471)       # the LEVEL input (the student's factor 8.066)
ryd_st, _ = P.fit_ryd6(Ra, Ea * 8.066)
lj_fit, _ = P.fit_lj(Ra, Ea * 8.066)
lj_site = P.LJ(np.mean([14.4580644, 12.1491438, 13.048918]) * 8.066, np.mean([3.26503764, 3.38921963, 3.54457878]))
cand = {"ILJ": ilj_st, "Ryd 6": ryd_st, "LJ (fit of the mean)": lj_fit, "LJ (mean of the sites)": lj_site}
Bex = {}
for name, V in cand.items():
    c6 = getattr(V, "C6", None)
    Bex[name] = np.array([Bcl(V, T, c6) for T in TEXP])
    print("  %-22s exact: %s" % (name, " ".join("%8.3f" % b for b in Bex[name])))
for s in ("LJ", "LJ (MC)", "ILJ", "ILJ (MC)", "Ryd 6", "Ryd 6 (MC)"):
    print("  article %-15s    %s" % (s, " ".join("%8.3f" % b for b in series(("a", s)))))
dI = np.max(np.abs(Bex["ILJ"] - series(("a", "ILJ"))))
dIm = np.max(np.abs(Bex["ILJ"] - series(("a", "ILJ (MC)"))))
dR = np.max(np.abs(Bex["Ryd 6"] - series(("a", "Ryd 6"))))
print("  |exact - article|: ILJ quadrature %.3f ; ILJ MC %.3f ; Ryd6 quadrature %.3f cm^3/mol" % (dI, dIm, dR))
sI = series(("a", "ILJ")) - Bex["ILJ"]
print("  article ILJ - exact: %s cm^3/mol" % " ".join("%+.3f" % d for d in sI))
check("Ryd6: the article's quadrature reproduces the exact integral to 1 cm^3/mol", dR < 1.0, "%.3f" % dR)
check("ILJ: the article's quadrature lies above the exact integral of the same ILJ by more than 1 cm^3/mol at all"
      " T (error of the region scheme; section 8)", np.all(sI > 1.0), "%.2f to %.2f" % (sI.min(), sI.max()))
control("ILJ: the student's Monte Carlo is off by more than 1 cm^3/mol (the bias of n-1 terms + noise)", dIm > 1.0,
        "%.3f" % dIm)
dl = {k: np.max(np.abs(Bex[k] - series(("a", "LJ")))) for k in ("LJ (fit of the mean)", "LJ (mean of the sites)")}
print("  article's LJ vs exact LJ: fit of the mean %.3f ; mean of the sites %.3f" % tuple(dl.values()))
note("The article's 'LJ' is the most negative of the three because the fitted LJ deepens the tail (large"
     " C6 = 4 eps s^6), not because it is better: it is the worst fit to the points (script 11).")

# ------------------------------------------------------------------ 2
section("2. The 'Pirani' values of Figure 10(b): classical ILJ with eps = 13.60 meV, Rm = 3.83 A")
Bpi = series(("b", "Pirani"))
Tpi = np.array([t for t, _ in sorted(fig10[("b", "Pirani")])])
best = None
for beta in np.arange(7.0, 11.01, 0.05):
    V = P.ILJ(13.60 * cm, 3.83, beta)
    Bb = np.array([Bcl(V, T, V.C6) for T in Tpi])
    d = np.max(np.abs(Bb - Bpi))
    if best is None or d < best[0]:
        best = (d, beta, Bb)
print("  best beta = %.2f : B = %s (article: %s) ; max |diff| = %.3f"
      % (best[1], " ".join("%.2f" % b for b in best[2]), " ".join("%.2f" % b for b in Bpi), best[0]))
V9 = P.ILJ(13.60 * cm, 3.83, 9.0)
B9 = np.array([Bcl(V9, T, V9.C6) for T in Tpi])
print("  beta = 9 (the value 'for noble gases' quoted in the article): %s" % " ".join("%.2f" % b for b in B9))
check("the 'Pirani' points are the classical B of an isotropic ILJ with Pirani's parameters (to 1 cm^3/mol)",
      best[0] < 1.0, "beta = %.2f" % best[1])

# ------------------------------------------------------------------ 3
section("3. Classical B12 (cm^3/mol) of the curated isotropic means")
POT = {}
TAB = {}
for g in GASES:
    a = FIT["gases"][g]
    ilj = P.ILJ(a["ILJ"][0] * cm, a["ILJ"][1], a["ILJ"][2])
    sp = spline_mean(a)
    ryd = P.Ryd6(a["Ryd6"][0] * cm, a["Ryd6"][1], a["Ryd6"][2:])
    sites = [spline_site(a, s) for s in (1, 2, 3)]
    R0s = max(a["R_s%d" % s][0] for s in (1, 2, 3))
    leg = P.LegendreSites(sites, [XS[1], XS[2], XS[3]], Rlow=R0s, wall=sp)
    V0 = leg.component(0)
    POT[g] = dict(spline=sp, ILJ=ilj, Ryd6=ryd, V0=V0, sites=sites, leg=leg)
    C6sp = sp.C6
    TAB[g] = {}
    TAB[g]["spline"] = np.array([Bcl(sp, T, C6sp) for T in TG])
    TAB[g]["ILJ"] = np.array([Bcl(ilj, T, ilj.C6) for T in TG])
    TAB[g]["Ryd6"] = np.array([Bcl(ryd, T, None) for T in TG])
    C60 = np.mean([p.C6 for p in sites])          # P0 of the C6 tail (the sites have their own tail)
    TAB[g]["V0"] = np.array([Bcl(V0, T, None) for T in TG])
    print("  %s:  T = %s" % (g, " ".join("%8.2f" % T for T in TG)))
    for k in ("spline", "ILJ", "Ryd6", "V0"):
        print("     %-7s %s" % (k, " ".join("%8.2f" % b for b in TAB[g][k])))
    i296 = list(TG).index(296.15)
    i100 = list(TG).index(100.0)
    # the wall below the first point: the one used (_harness rule) against the alternatives
    R_, E_ = np.array(a["R"]), np.array(a["E"]) * cm
    sp_exp = P.Spline(R_, E_)                      # exponential matching value and slope at the 1st point
    used = "ILJ" if sp.wall is not None else "exponential"
    print("     wall below %.2f A (V = %.1f cm^-1): %s used" % (R_[0], sp_exp.V0, used))
    alt = {}
    if used == "ILJ":
        alt["exponential (b = %.2f A^-1)" % sp_exp.b] = sp_exp
    else:
        alt["ILJ"] = P.Spline(R_, E_, wall=ilj)
    # graft: the shape of a curve of the same method, in another basis, that goes further down the wall
    for basis in ("aug-cc-pvtz", "aug-cc-pvqz"):
        f = os.path.join(DATA, g, "%s_%s_mean.csv" % (a["method"], basis))
        if basis != a["basis"] and os.path.exists(f):
            d = np.loadtxt(f, delimiter=",", skiprows=1)
            if d[0, 0] < R_[0] - 1e-9:
                alt["graft %s %s (from %.1f A)" % (a["method"], basis, d[0, 0])] = \
                    P.Spline(R_, E_, wall=P.Spline(d[:, 0], d[:, 1] * cm))
    Bu = [TAB[g]["spline"][list(TG).index(T)] for T in (100.0, 296.15, 1000.0)]
    print("     %-40s V(2.8 A) = %8.0f cm^-1 ; B(100, 296, 1000 K) = %8.2f %8.2f %8.2f"
          % ("used (%s)" % used, float(sp(np.array([2.8]))[0]), *Bu))
    TAB[g]["walls"] = {}
    for name, V in alt.items():
        Bv = [Bcl(V, T, V.C6) for T in (100.0, 296.15, 1000.0)]
        TAB[g]["walls"][name] = Bv
        print("     %-40s V(2.8 A) = %8.0f cm^-1 ; B(100, 296, 1000 K) = %8.2f %8.2f %8.2f"
              % (name, float(V(np.array([2.8]))[0]), *Bv))
        d296 = abs(Bv[1] / Bu[1] - 1)
        if name.startswith("graft"):
            check("%s: the wall used agrees with the %s to 1 %% in B(296 K)" % (g, name), d296 < 0.01,
                  "%.2f %%" % (100 * d296))
        elif name.startswith("exponential"):
            control("%s: the ill-conditioned exponential (b = %.1f A^-1) would give B(296 K) more than 5 %% different"
                    % (g, sp_exp.b), d296 > 0.05, "%.1f %%" % (100 * d296))
        else:
            check("%s: at 296 K B does not depend on the wall (exponential vs ILJ, < 1 %%)" % g, d296 < 0.01,
                  "%.2f %%" % (100 * d296))
    if used == "ILJ":
        mu_ = reduced_mass(g)
        w1 = [VI.B_wk(P_, 296.15, mu_, 1, Rt=40.0, lo=0.8, hi=40.0) for P_ in (sp, sp_exp)]
        print("     B_WK1(296 K): wall used %.3f vs exponential %.3f cm^3/mol" % tuple(w1))
    # Boyle temperature
    Tb = np.interp(0.0, TAB[g]["spline"], TG) if np.any(TAB[g]["spline"] > 0) else np.nan
    print("     Boyle temperature (B = 0, spline): %.0f K" % Tb)

# ------------------------------------------------------------------ 4
section("4. Quantum corrections: Wigner-Kirkwood and the exact quantum B (Beth-Uhlenbeck)")
QM = {}
for g in GASES:
    mu = reduced_mass(g)
    sp = POT[g]["spline"]
    B1 = np.array([VI.B_wk(sp, T, mu, 1, Rt=40.0, lo=0.8, hi=40.0) for T in TG])
    B2 = np.array([VI.B_wk(sp, T, mu, 2, Rt=40.0, lo=0.8, hi=40.0) for T in TG])
    TAB[g]["WK1"], TAB[g]["WK2"] = B1, B2
    print("  %s: B_WK1 = %s" % (g, " ".join("%8.3f" % b for b in B1)))
    print("      B_WK2 = %s" % " ".join("%8.3f" % b for b in B2))
    print("      B_cl + WK1 + WK2 = %s" % " ".join("%8.2f" % b for b in TAB[g]["spline"] + B1 + B2))
    check("%s: positive quantum correction (B_WK1 > 0), decreasing with T" % g, np.all(B1 > 0) and np.all(np.diff(B1) < 0))
lv_all = {g: {int(J): np.array(e) for J, e in LV["levels"][g]["spline"].items()} for g in GASES}
targets = {"He": (50.0, 100.0, 200.0, 296.15), "Ne": (100.0, 296.15), "Ar": (238.15, 296.15)}
for g, Ts in targets.items():
    mu = reduced_mass(g)
    sp = POT[g]["spline"]
    K = rovib.kinetic_factor(mu)
    for T in Ts:
        t0 = time.time()
        kmax = np.sqrt(25.0 / (VI.beta_cm(T) * K))
        ks = np.linspace(1e-3, kmax, 500)
        Rb = 16.0
        ls = np.arange(0, int(kmax * Rb) + 1)
        d = scattering.phase_shifts(sp, mu, ls, ks, 2.4, Rb, 0.004)
        Bq, Bb, Bc_ = VI.B_quantum(lv_all[g], d, ls, ks, T, mu)
        Bq += -2 * np.pi * NA * VI._tail_mayer(VI.beta_cm(T), sp.C6, Rb) * 1e-24
        Bc = Bcl(sp, T, sp.C6)
        b1 = VI.B_wk(sp, T, mu, 1, Rt=40.0, lo=0.8, hi=40.0)
        b2 = VI.B_wk(sp, T, mu, 2, Rt=40.0, lo=0.8, hi=40.0)
        # Levinson for the potential TRUNCATED at Rb: levels shallower than ~3|V(Rb)| may no longer be bound
        Vt = abs(float(sp(np.array([Rb]))[0]))
        nl = {l: len(lv_all[g].get(l, [])) for l in range(6)}
        nl_min = {l: int(np.sum(np.array(lv_all[g].get(l, [])) < -3 * Vt)) for l in range(6)}
        lev = [(l, d[l, 0] / np.pi, nl.get(l, 0), nl_min.get(l, 0)) for l in range(min(4, len(ls)))]
        QM[(g, T)] = (Bq, Bc, b1, b2)
        print("  %s T = %6.2f K: B_qm = %9.4f ; B_cl = %9.4f ; B_cl+WK1 = %9.4f ; +WK2 = %9.4f ; (Bq-Bc)/WK1 = %.3f  [%d l]"
              % (g, T, Bq, Bc, Bc + b1, Bc + b1 + b2, (Bq - Bc) / b1, len(ls)))
        print("      (time: %.0f s)" % (time.time() - t0))
        print("      Levinson delta_l(k->0)/pi vs DVR bound states (l = 0..3; in parentheses, those deeper"
              " than 3|V(Rb)| = %.3f cm^-1): %s" % (3 * Vt, ", ".join("%.2f/%d(%d)" % (x, n, m) for _, x, n, m in lev)))
        check("%s %.0f K: Levinson -- delta_l(0)/pi integer, between the deep levels and all DVR levels (l = 0..3)"
              % (g, T), all(abs(x - round(x)) < 0.1 and m - 0.1 < x < n + 0.1 for _, x, n, m in lev))
        check("%s %.0f K: B_qm = B_cl + WK1 + WK2 to 15 %% of the quantum correction" % (g, T),
              abs(Bq - (Bc + b1 + b2)) < 0.15 * abs(Bq - Bc) + 0.02, "remainder %.4f" % (Bq - Bc - b1 - b2))

# ------------------------------------------------------------------ 5
section("5. Anisotropy: <exp(-V(R,x)/kT)> over x = cos(theta) in the V0 + V1 P1 + V2 P2 model (classical)")
xg, wg = np.polynomial.legendre.leggauss(40)
for g in GASES:
    leg = POT[g]["leg"]
    ori = [leg.orientation(x) for x in xg]
    Ban = np.array([VI.B_anisotropic(ori, T, weights=wg / 2, lo=0.8, hi=40.0) for T in TG])
    B3s = np.array([VI.B_anisotropic(POT[g]["sites"], T, lo=0.8, hi=40.0) for T in TG])
    TAB[g]["aniso"], TAB[g]["mayer3"] = Ban, B3s
    print("  %s: V0 isotropic  %s" % (g, " ".join("%8.2f" % b for b in TAB[g]["V0"])))
    print("      anisotropic    %s" % " ".join("%8.2f" % b for b in Ban))
    print("      Mayer 3 sites  %s" % " ".join("%8.2f" % b for b in B3s))
    check("%s: anisotropic B < B of the isotropic V0 at all T (Jensen)" % g, np.all(Ban < TAB[g]["V0"]))

# ------------------------------------------------------------------ 6
section("6. NH3-Ar: comparison with experiment (Figure 10b) and with Pirani, cm^3/mol")
iT = [list(TG).index(T) for T in TEXP]
rows = [("experiment (Fig. 10b)", BEXP), ("Pirani (Fig. 10b)", Bpi),
        ("article, LJ (Fig. 10b)", series(("b", "LJ"))),
        ("mean of 3 sites, classical", TAB["Ar"]["spline"][iT]),
        ("  + quantum (WK1+WK2)", (TAB["Ar"]["spline"] + TAB["Ar"]["WK1"] + TAB["Ar"]["WK2"])[iT]),
        ("Legendre V0, classical", TAB["Ar"]["V0"][iT]),
        ("anisotropic (P0-P2), classical", TAB["Ar"]["aniso"][iT]),
        ("  + quantum (WK1 of the spline)", (TAB["Ar"]["aniso"] + TAB["Ar"]["WK1"])[iT])]
print("  %-32s %s" % ("T (K)", " ".join("%8.2f" % T for T in TEXP)))
for name, b in rows:
    print("  %-32s %s" % (name, " ".join("%8.2f" % x for x in b)))
gap_iso = np.mean(BEXP - TAB["Ar"]["spline"][iT])
gap_an = np.mean(BEXP - (TAB["Ar"]["aniso"] + TAB["Ar"]["WK1"])[iT])
print("  mean difference experiment - calculation: isotropic %.2f ; anisotropic + quantum %.2f cm^3/mol"
      % (gap_iso, gap_an))
i296e = list(TEXP).index(296.15)
dan = (TAB["Ar"]["aniso"] - TAB["Ar"]["spline"])[iT]
d3s = (TAB["Ar"]["mayer3"] - TAB["Ar"]["spline"])[iT]
print("  anisotropic (P0-P2) - mean of 3 sites: %s ; Mayer 3 sites - mean of 3 sites: %s cm^3/mol"
      % (" ".join("%+.2f" % d for d in dan), " ".join("%+.2f" % d for d in d3s)))
check("the anisotropy of the 3-site model (P0-P2 or Mayer average over the 3 sites) moves B(296 K) by less than"
      " 3 cm^3/mol: it does not close the ~20 cm^3/mol gap to experiment",
      abs(dan[i296e]) < 3 and abs(d3s[i296e]) < 3 and abs(BEXP[i296e] - TAB["Ar"]["spline"][i296]) > 15,
      "%+.2f and %+.2f against %.2f" % (dan[i296e], d3s[i296e], BEXP[i296e] - TAB["Ar"]["spline"][i296]))
note("The 3-site model only samples three orientations in a plane; a full V(R, theta, phi) surface"
     " may have a larger anisotropy. With this model, however, the anisotropy does not explain the experiment.")
note("The quantum correction has the opposite sign (less negative B): it does not help to reach the experiment.")

# ------------------------------------------------------------------ 7
section("7. Bound part: B_bound = -(N_A/2) K_c; how much of B comes from the bound complexes")
for g in GASES:
    mu = reduced_mass(g)
    out = []
    for T in (50.0, 100.0, 238.15, 296.15):
        q = CX.partition(lv_all[g], T)[0][0]
        Kc = CX.lambda3_A3(T, mu) * q
        Bl = -0.5 * NA * Kc * 1e-24
        Bb2 = VI.B_bound(lv_all[g], T, mu)
        out.append("T=%.0f: B_bound = %.3f (%.1f %% of B_cl)" % (T, Bl, 100 * Bl / TAB[g]["spline"][list(TG).index(T)]))
        check("%s %.0f K: B_bound by virial.B_bound = -(N_A/2) Lambda^3 q (complexation)" % (g, T), rel(Bl, Bb2) < 1e-12)
    print("  %s: %s" % (g, " | ".join(out)))

# ------------------------------------------------------------------ 8
section("8. The article's region scheme (B1 core + Gauss 6 and 10 + tail) and the MC, against the exact value"
        " (Ar ILJ, 296.15 K)")
V = ilj_st
T = 296.15
Bx = Bcl(V, T, V.C6)
rng = np.random.default_rng(20260925)
for (R1, R2, R3) in ((3.0, 4.5, 8.0), (3.2, 4.0, 6.0), (3.4, 5.0, 10.0)):
    Bg = VI.B_gauss_regions(V, T, R1, R2, R3, 6, 10, C6=V.C6)
    print("  R1, R2, R3 = %.1f, %.1f, %.1f A: Gauss 6+10 + tail = %.3f ; exact = %.3f ; error = %+.3f"
          % (R1, R2, R3, Bg, Bx, Bg - Bx))
for n in (1000, 100000):
    Bm, sm = VI.B_montecarlo(V, T, 3.0, 40.0, n, rng)
    print("  MC uniform in [3, 40] A, n = %6d: %.3f +- %.3f (exact %.3f)" % (n, Bm, sm, Bx))
Bm, sm = VI.B_montecarlo(V, T, 3.0, 40.0, 100000, rng)
check("unbiased MC (n terms) with 1e5 points agrees with the exact value within 3 standard deviations",
      abs(Bm - Bx) < 3 * sm, "%.3f +- %.3f" % (Bm - Bx, sm))
Bb = Bm * (100000 - 1) / 100000
note("With the sum from i = 1 to n-1 (eq. 24) the relative bias is 1/n: small for large n; the error of the"
     " article's MC (ILJ, section 1) is larger than that, so it comes from something else (small n or the interval).")

with open(os.path.join(DATA, "virial.json"), "w") as f:
    json.dump({"T": TG.tolist(), "B": {g: {k: np.asarray(v).tolist() for k, v in TAB[g].items()} for g in GASES},
               "exp_Ar": {"T": TEXP.tolist(), "B": BEXP.tolist()},
               "qm": {"%s_%g" % k: v for k, v in QM.items()}}, f, indent=1)
summary()
