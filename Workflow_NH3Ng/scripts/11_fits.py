#!/usr/bin/env python3
"""11_fits.py -- ILJ, Ryd6 and LJ fits of the PECs (DVRKing/potentials.py) and the C6 of the components.

1. Reproduces the student's fits (same input files, same form, unweighted least squares): the
   spreadsheet 'Ajustes - GN-NH3.xlsx' and the info_ajuste_*.txt files.
2. Fits the curated isotropic means (script 10) of the four best cases: ILJ, Ryd6, LJ and the
   model-free spline; residuals, parameters, implicit tail of each form.
3. Mean of the per-site parameters (what went into the He LEVEL input and into Table 2) x fit of the mean.
4. C6 from the tails of the SAPT components (E_disp, E_ind; R >= 6 A), compared in consistent
   units with Pirani (eps Rm^6) and with Olney (a.u.). E_elst has no R^-6 tail.
5. Writes data/fits.json for the following scripts.

Energies in meV in the fits (as the student did); the conversion to cm^-1 is done in the following scripts.
Usage (from the Workflow_NH3Ng folder):  python scripts/11_fits.py > output/11_fits.txt
"""
import csv
import json
import os

import numpy as np
from scipy.interpolate import CubicSpline

from _harness import (DATA, RAW_DATA, GASES, MEV_CM, control, note, rel, summary, section,
                      title, check)
import potentials as P

BEST = {"He": ("sapt2+", "aug-cc-pv5z"), "Ne": ("sapt2+", "aug-cc-pv5z"),
        "Ar": ("sapt0", "aug-cc-pvqz"), "Kr": ("sapt0", "aug-cc-pvqz")}
AU_C6 = 1e-3 / 27.211386245988 / 0.529177210903**6      # 1 meV A^6 in Eh a0^6
# the N -> Ng direction is +x at all sites (Psi4 input: Ng at (d, 0, 0)); C3 axis of NH3 from each .xyz
H_XYZ = {1: [(-0.3816, -0.9377, 0.0), (-0.3816, 0.4689, -0.8121), (-0.3816, 0.4689, 0.8121)],
         2: [(0.3816, -0.9377, 0.0), (0.3816, 0.4689, 0.8121), (0.3816, 0.4689, -0.8121)],
         3: [(1.0123733748, 0.0, 0.0), (-0.2904748162, 0.9698538865, 0.0), (-0.2904748162, -0.3901580064, -0.8879151374)]}


def cos_theta(site):
    """cos of the angle between N->Ng (+x) and the C3 axis pointing toward the H side."""
    v = np.sum(np.array(H_XYZ[site]), axis=0)
    return v[0] / np.linalg.norm(v)
EVA6 = 1e-3                                               # 1 meV A^6 in eV A^6


def read_dat(rel_path, col=5):
    d = np.loadtxt(os.path.join(RAW_DATA, rel_path), comments="#", ndmin=2)
    return d[:, 0], d[:, col]


def read_csv(gas, name):
    with open(os.path.join(DATA, gas, name)) as f:
        r = csv.reader(f)
        header = next(r)
        d = np.array([[float(x) for x in l] for l in r])
    return header, d


title("11 - FITS OF THE PECs (ILJ, RYD6, LJ) AND THE C6 OF THE COMPONENTS")

# ------------------------------------------------------------------ 1. reproduction
section("1. Reproduction of the student's fits (same files, unweighted least squares)")
cases = [
    ("He 5Z s1 ILJ", "ajustes-aug-cc-pv5z/He_sapt2+_aug-cc-pv5z/He_sapt2+_aug-cc-pv5z/sitio1/ILJ/sapt2+_s1_aug-cc-pv5z.dat", 5,
     (1.85935731, 3.71706806, 7.63557074), 0.00147613),
    ("He 5Z s2 ILJ", "ajustes-aug-cc-pv5z/He_sapt2+_aug-cc-pv5z/He_sapt2+_aug-cc-pv5z/sitio2/ILJ/sapt2+_s2_aug-cc-pv5z.dat", 5,
     (1.62314027, 3.85646155, 7.7851743), 0.00032857),
    ("He 5Z s3 ILJ", "ajustes-aug-cc-pv5z/He_sapt2+_aug-cc-pv5z/He_sapt2+_aug-cc-pv5z/sitio3/ILJ/sapt2+_s3_aug-cc-pv5z.dat", 5,
     (2.57200422, 3.72957628, 10.7748476), 0.01544528),
    ("He 5Z mean ILJ", "ajustes-aug-cc-pv5z/He_sapt2+_aug-cc-pv5z/He_sapt2+_aug-cc-pv5z/media/ILJ/medias_He_amonia.dat", 1,
     (2.00432582, 3.76352608, 8.99453017), 3.5139e-04),
    ("He QZ mean ILJ (top of spreadsheet)", "ajustes-aug-cc-pvqz/He_sapt2+_aug-cc-pvqz/medias_He_amonia.dat", 1,
     (1.92020601, 3.78005815, 8.99177469), None),
    ("Ne 5Z mean ILJ", "ajustes-aug-cc-pv5z/Ne_sapt2+_aug-cc-pv5z/media/ILJ/medias_Ne_amonia.dat", 1,
     (5.35838196, 3.65753962, 9.48695173), None),
    ("Ne QZ mean ILJ (top; LEVEL input)", "ajustes-aug-cc-pvqz/Ne_sapt2+_aug-cc-pvqz/medias_Ne_amonia.dat", 1,
     (4.97218097, 3.68378001, 9.430577), None),
    ("Ar mean ILJ (LEVEL input)", "ajustes-aug-cc-pvqz/Ar_sapt0_aug-cc-pvqz/medias_Ar_amonia.dat", 1,
     (13.1810776, 3.86538685, 8.56674471), 0.17078977),
    ("Kr mean ILJ (LEVEL input)", "ajustes-aug-cc-pvqz/Kr_sapt0_aug-cc-pvqz/medias_Kr_amonia.dat", 1,
     (16.5732552, 3.97821889, 8.20913891), None),
]
reproduced = {}
for name, path, col, ref, chi_ref in cases:
    R, E = read_dat(path, col)
    pot, info = P.fit_ilj(R, E)
    x = info["x"]
    err = max(rel(a, b) for a, b in zip(x, ref))
    s = "eps = %.8f  Rm = %.8f  beta = %.8f  chi2 = %.8g (%d pts)" % (x[0], x[1], x[2], info["chi2"], len(R))
    print("  %-36s %s" % (name, s))
    ok = err < 2e-6 and (chi_ref is None or rel(info["chi2"], chi_ref) < 1e-4)
    check("%s: spreadsheet parameters reproduced (rel. < 2e-6)%s" % (name, "" if chi_ref is None else " and chi2"),
          ok, "max rel = %.1e" % err)
    reproduced[name] = x
# Ryd6 of He 5Z site 1 (row 27 of the spreadsheet)
R, E = read_dat("ajustes-aug-cc-pv5z/He_sapt2+_aug-cc-pv5z/He_sapt2+_aug-cc-pv5z/sitio1/Ryd6/sapt2+_s1_aug-cc-pv5z.dat", 5)
refR = (1.85799722, 3.71298482, 1.78443785, -0.98488759, 0.73307162, -0.21007977, 0.03781842, -7.1823e-07)
pot, info = P.fit_ryd6(R, E, p0=refR)
x = info["x"]
print("  He 5Z s1 Ryd6: De = %.8f Re = %.8f c = %s  chi2 = %.6g" % (x[0], x[1], np.array2string(x[2:], precision=6), info["chi2"]))
check("He 5Z s1 Ryd6: De, Re and c1..c5 of the spreadsheet reproduced (rel. < 1e-4; c6 ~ 0 is poorly determined)",
      max(rel(a, b) for a, b in zip(x[:7], refR[:7])) < 1e-4 and abs(x[7]) < 1e-5,
      "c6 = %.2e (spreadsheet -7.2e-07)" % x[7])
note("The 'He' row at the top of the spreadsheet (1.9202 meV) is SAPT2+/aug-cc-pVQZ, not the aV5Z the article uses for He.")
note("The 'Ne' row at the top (4.9722 meV; LEVEL input for Ne) is also aug-cc-pVQZ: the 3 Ne levels in the article are not from aV5Z.")
note("The LEVEL input for He used De = mean of the sites (2.0182 meV), Re of SITE 3 (3.72958 A) and the mean beta.")
he_level = (2.01816727, 3.72957628, 8.73186421)
he_ilj_mean = reproduced["He 5Z mean ILJ"]
check("LEVEL input (He): De = mean of the per-site De (1.8594; 1.6231; 2.5720)",
      abs(np.mean([1.85935731, 1.62314027, 2.57200422]) - he_level[0]) < 1e-7)
control("LEVEL input (He): the Re used (3.72958) is NOT the mean of the sites (3.76770) nor that of the fit of the mean",
        abs(np.mean([3.71706806, 3.85646155, 3.72957628]) - he_level[1]) > 0.03 and abs(he_ilj_mean[1] - he_level[1]) > 0.03,
        "Re(site 3) = 3.72958; mean = %.5f; fit of the mean = %.5f" % (np.mean([3.71706806, 3.85646155, 3.72957628]), he_ilj_mean[1]))

# ------------------------------------------------------------------ 2. our fits of the curated means
section("2. Fits of the curated isotropic means (best cases): ILJ, Ryd6, LJ")
fits = {}
for g in GASES:
    met, bas = BEST[g]
    header, d = read_csv(g, "%s_%s_mean.csv" % (met, bas))
    R, E = d[:, 0], d[:, 1]
    pi, ii = P.fit_ilj(R, E)
    pr, ir = P.fit_ryd6(R, E)
    pl, il = P.fit_lj(R, E)
    sp = P.Spline(R, E)
    Rm_s, Vm_s = sp.minimum(R[0], R[-1])
    Re_r, Vr = pr.minimum(R[0], R[-1])
    print("  %s %s/%s (%d pts, %.2f-%.2f A)" % (g, met, bas, len(R), R[0], R[-1]))
    print("     spline: Rm = %.4f A, De = %.5f meV" % (Rm_s, -Vm_s))
    print("     ILJ : eps = %.5f meV, Rm = %.5f A, beta = %.4f ; rms = %.2e meV, max|res| = %.2e"
          % (pi.eps, pi.Rm, pi.beta, ii["rms"], ii["maxabs"]))
    print("     Ryd6: De = %.5f meV, Re = %.5f A, c1 = %.4f ; rms = %.2e meV, max|res| = %.2e"
          % (pr.De, pr.Re, pr.c[0], ir["rms"], ir["maxabs"]))
    print("     LJ  : eps = %.5f meV, sigma = %.5f A (Rm = %.4f) ; rms = %.2e meV, max|res| = %.2e"
          % (pl.eps, pl.sigma, pl.Rm, il["rms"], il["maxabs"]))
    check("%s: ILJ and Ryd6 fit the mean with rms < 1 %% of the well; LJ worse than both" % g,
          ii["rms"] < 0.01 * pi.eps and ir["rms"] < 0.01 * pr.De and il["rms"] > max(ii["rms"], ir["rms"]),
          "rms ILJ/Ryd6/LJ = %.1e/%.1e/%.1e" % (ii["rms"], ir["rms"], il["rms"]))
    check("%s: Ryd6 with c1 > 0 (the |c1| of eq. 14 is harmless)" % g, pr.c[0] > 0, "c1 = %.4f" % pr.c[0])
    # tail: where the fits diverge from the spline beyond the data
    Rt = np.array([10.0, 12.0, 15.0])
    print("     tail beyond the data, V(R) in meV at R = 10, 12, 15 A:")
    for nm, pp in (("spline(-C6/R^6-C8/R^8)", sp), ("ILJ", pi), ("Ryd6", pr), ("LJ", pl)):
        print("        %-24s %s" % (nm, "  ".join("%.3e" % v for v in pp(Rt))))
    q10 = pr(np.array([10.0]))[0] / sp(np.array([10.0]))[0]
    q15 = pr(np.array([15.0]))[0] / sp(np.array([15.0]))[0]
    check("%s: Ryd6/spline drops by more than 10x from 10 to 15 A (exponential decay: Ryd6 has no C6 tail)" % g,
          q10 / q15 > 10, "%.3f -> %.4f" % (q10, q15))
    fits[g] = {"method": met, "basis": bas, "R": list(R), "E": list(E),
               "ILJ": [pi.eps, pi.Rm, pi.beta], "Ryd6": [pr.De, pr.Re] + list(pr.c),
               "LJ": [pl.eps, pl.sigma], "spline_min": [Rm_s, -Vm_s],
               "rms": {"ILJ": ii["rms"], "Ryd6": ir["rms"], "LJ": il["rms"]},
               "cov_ILJ": ii["cov"].tolist()}
    # per site
    ps = []
    for s in (1, 2, 3):
        _, ds = read_csv(g, "%s_%s_s%d.csv" % (met, bas, s))
        pis, iis = P.fit_ilj(ds[:, 0], ds[:, 1])
        ps.append([pis.eps, pis.Rm, pis.beta])
        fits[g]["ILJ_s%d" % s] = [pis.eps, pis.Rm, pis.beta]
        fits[g]["R_s%d" % s] = list(ds[:, 0])
        fits[g]["E_s%d" % s] = list(ds[:, 1])
    fits[g]["ILJ_mean_param"] = list(np.mean(ps, axis=0))

# ------------------------------------------------------------------ 3. mean of parameters x fit of the mean
section("3. 'Mean of per-site parameters' x 'fit of the mean curve' x Table 2 of the article")
tab2 = {"He": (3.77, 2.02), "Ne": (3.63, 5.44), "Ar": (3.83, 13.58), "Kr": (3.97, 17.32)}
exper = {"He": (3.70, 2.45), "Ne": (3.67, 5.55), "Ar": (3.83, 13.60), "Kr": (3.94, 17.70)}
print("  %-3s %22s %22s %22s %16s %14s" % ("", "ILJ of mean (Rm, De)", "mean of ILJ/site", "mean grid min.",
                                           "Table 2", "Pirani"))
dRmax = dDemax = 0.0
for g in GASES:
    a = fits[g]
    mp = a["ILJ_mean_param"]
    # mean of the grid minima of the 3 sites (what the article calls mean values)
    mins = []
    for s in (1, 2, 3):
        Rs, Es = np.array(a["R_s%d" % s]), np.array(a["E_s%d" % s])
        i = int(np.argmin(Es))
        mins.append((Rs[i], -Es[i]))
    mg = np.mean(mins, axis=0)
    print("  %-3s %10.4f %10.4f   %10.4f %10.4f   %10.4f %10.4f   %6.2f %7.2f   %6.2f %6.2f"
          % (g, a["ILJ"][1], a["ILJ"][0], mp[1], mp[0], mg[0], mg[1], tab2[g][0], tab2[g][1],
             exper[g][0], exper[g][1]))
    triples = [(a["ILJ"][1], a["ILJ"][0]), (mp[1], mp[0]), (mg[0], mg[1])]
    dRmax = max(dRmax, max(t[0] for t in triples) - min(t[0] for t in triples))
    dDemax = max(dDemax, (max(t[1] for t in triples) - min(t[1] for t in triples)) / min(t[1] for t in triples))
    check("%s: Table 2 of the article is the mean of the GRID minima of the 3 sites (Rm to 0.01 A, De to 0.4 %%)" % g,
          abs(mg[0] - tab2[g][0]) < 0.011 and rel(mg[1], tab2[g][1]) < 0.004,
          "grid: %.3f A, %.3f meV" % tuple(mg))
note("Three definitions of the mean well differ by up to %.3f A and %.1f %% in De; the one for the potential used in the levels and in"
     % (dRmax, 100 * dDemax))
note("B(T) must be that of the fit of the mean curve (the isotropic potential), not the mean of the parameters.")

# ------------------------------------------------------------------ 3b. Legendre projection
section("3b. Isotropic V0 by Legendre projection (P0, P1, P2) of the 3 sites, NH3 as a symmetric top")
c3 = cos_theta(3)
p2 = lambda c: 0.5 * (3 * c * c - 1)
print("  cos(th): site 1 = %.4f (lone pair), site 2 = %.4f (H side), site 3 = %.4f (N-H bond, th = %.1f degrees)"
      % (cos_theta(1), cos_theta(2), c3, np.degrees(np.arccos(c3))))
print("  weight of P2 in the mean of the 3 sites = %.4f (spherical: 0); weight of P1 = %.4f" %
      (np.mean([p2(cos_theta(s)) for s in (1, 2, 3)]), np.mean([cos_theta(s) for s in (1, 2, 3)])))
M = np.array([[1, cos_theta(s), p2(cos_theta(s))] for s in (1, 2, 3)])
check("the [P0 P1 P2] matrix at the 3 sites is invertible (the projection exists)", abs(np.linalg.det(M)) > 0.1,
      "det = %.3f" % np.linalg.det(M))
for g in GASES:
    a = fits[g]
    Rg = np.array(a["R"])
    Vs = np.array([CubicSpline(np.array(a["R_s%d" % s]), np.array(a["E_s%d" % s]))(Rg) for s in (1, 2, 3)])
    V012 = np.linalg.solve(M, Vs)
    V0 = V012[0]
    p0, i0 = P.fit_ilj(Rg, V0)
    sp0 = CubicSpline(Rg, V0)
    Rq = np.linspace(Rg[0], Rg[-1], 200001)
    i0 = int(np.argmin(sp0(Rq)))
    Rm0, Vm0 = Rq[i0], float(sp0(Rq[i0]))
    print("  %s: V0 (Legendre): Rm = %.4f A, De = %.4f meV (ILJ: eps = %.4f, Rm = %.4f, beta = %.3f) | mean 3 sites: %.4f A, %.4f meV | Pirani %.2f A, %.2f meV"
          % (g, Rm0, -Vm0, p0.eps, p0.Rm, p0.beta, a["spline_min"][0], a["spline_min"][1], exper[g][0], exper[g][1]))
    a["V0_legendre"] = list(V0)
    a["ILJ_V0"] = [p0.eps, p0.Rm, p0.beta]
note("V0 assumes V(R,th) = V0 + V1 P1 + V2 P2 and no dependence on phi: with 3 sites the projection is exact only in this model.")
note("It serves as an uncertainty range for the isotropic potential, not as a better potential.")

# ------------------------------------------------------------------ 4. C6 of the components
section("4. C6 from the tails of the SAPT components (R >= 6 A): -C6/R^6 - C8/R^8 at each site")
olney_au = {"He": 11.06, "Ne": 22.28, "Ar": 75.76, "Kr": None}      # Table 3 of the article (a.u.)
pirani_eva6 = {"He": 6.29, "Ne": 13.6, "Ar": 42.90, "Kr": 66.2}     # Table 3 of the article (eV A^6)
cvdw_article = {"He": 12.64, "Ne": 19.44, "Ar": 102.96, "Kr": 137.00}
alpha_au = {"He": 1.3832, "Ne": 2.6669, "Ar": 11.083, "Kr": 16.79}   # static polarizabilities (a.u.)
mu_nh3_au = 0.5789                                                  # dipole moment of NH3 (1.471 D)
c6s = {}
for g in GASES:
    met, bas = BEST[g]
    cd, ci, ce, ci_s = [], [], [], []
    for s in (1, 2, 3):
        header, d = read_csv(g, "%s_%s_s%d.csv" % (met, bas, s))
        R = d[:, 0]
        m = R >= 6.0 - 1e-9
        A = np.column_stack([-R[m] ** -6, -R[m] ** -8])
        cdisp = np.linalg.lstsq(A, d[m, 4], rcond=None)[0]
        cind = np.linalg.lstsq(A, d[m, 3], rcond=None)[0]
        m7 = R >= 7.0 - 1e-9
        A7 = np.column_stack([-R[m7] ** -6, -R[m7] ** -8])
        cdisp7 = np.linalg.lstsq(A7, d[m7, 4], rcond=None)[0]
        cd.append((cdisp[0], cdisp7[0]))
        ci.append(cind[0])
        ci_s.append((cind[0],))
        # electrostatics: the ratio E_elst/E_disp in the tail must go to zero if there is no R^-6 term
        ce.append((d[m, 2][-1] / d[m, 4][-1], R[m][-1]))
    cdm = np.mean([c[0] for c in cd])
    cdm7 = np.mean([c[1] for c in cd])
    cim = np.mean(ci)
    c6 = cdm + cim
    c6s[g] = {"C6_disp_meVA6": cdm, "C6_ind_meVA6": cim, "C6_meVA6": c6}
    print("  %s: C6,disp = %.1f meV A^6 (%.2f a.u.; fit R>=7: %.2f a.u.)  C6,ind = %.1f meV A^6 (%.3f a.u.)"
          % (g, cdm, cdm * AU_C6, cdm7 * AU_C6, cim, cim * AU_C6))
    print("      C6 = C6,disp + C6,ind = %.2f a.u. = %.3f eV A^6 ; alpha(Ng) mu(NH3)^2 = %.3f a.u. ;"
          " E_elst/E_disp at the last point (%.1f A) = %s"
          % (c6 * AU_C6, c6 * EVA6, alpha_au[g] * mu_nh3_au**2, ce[0][1], ", ".join("%.1e" % c[0] for c in ce)))
    check("%s: C6,disp stable with the tail window (R >= 6 x R >= 7 A, < 5 %%)" % g, rel(cdm, cdm7) < 0.05,
          "%.1f %%" % (100 * rel(cdm, cdm7)))
    fac = [(1 + 3 * cos_theta(s) ** 2) / 2 for s in (1, 2, 3)]
    pred = [alpha_au[g] * mu_nh3_au**2 * f for f in fac]
    c6i = [c[0] * AU_C6 for c in ci_s]
    print("      C6,ind per site (a.u.), tail -C6/R^6 - C8/R^8: %s ; predicted alpha mu^2 (1+3cos^2)/2: %s"
          % (", ".join("%.3f" % x for x in c6i), ", ".join("%.3f" % x for x in pred)))
    m12 = 0.5 * (c6i[0] + c6i[1])
    check("%s: mean of sites 1 and 2 (opposite sides of the C3 axis) = 2 alpha mu^2 to 15 %%" % g,
          rel(m12, pred[0]) < 0.15, "%.3f x %.3f" % (m12, pred[0]))
    # the odd term: E_ind(s1) - E_ind(s2) must fall as R^-7 (dipole x quadrupole cross term), the sum as R^-6
    _, d1 = read_csv(g, "%s_%s_s1.csv" % (met, bas))
    _, d2 = read_csv(g, "%s_%s_s2.csv" % (met, bas))
    Rc = d1[:, 0][(d1[:, 0] >= 6.0 - 1e-9) & (d1[:, 0] <= d2[-1, 0])]
    e1 = d1[(d1[:, 0] >= 6.0 - 1e-9) & (d1[:, 0] <= d2[-1, 0]), 3]
    e2 = CubicSpline(d2[:, 0], d2[:, 3])(Rc)          # different grids for Ar and Kr: interpolate site 2
    pd = np.polyfit(np.log(Rc), np.log(np.abs(e1 - e2)), 1)[0]
    ps_ = np.polyfit(np.log(Rc), np.log(np.abs(e1 + e2)), 1)[0]
    print("      E_ind(s1) - E_ind(s2) ~ R^%.2f ; E_ind(s1) + E_ind(s2) ~ R^%.2f  (%d points, %.1f-%.1f A)"
          % (pd, ps_, len(Rc), Rc[0], Rc[-1]))
    check("%s: the difference between the two sides of the axis falls one power faster than the sum (odd term R^-7)" % g,
          abs(pd - ps_ + 1.0) < 0.35 and pd < ps_, "exponents %.2f and %.2f" % (pd, ps_))
    control("%s: the mean of the 3 sites is NOT the spherical mean: C6,ind(3 sites) / alpha mu^2 = %.2f (spherical: 1; weights: %.3f)"
            % (g, cim * AU_C6 / (alpha_au[g] * mu_nh3_au**2), np.mean(fac)),
            rel(cim * AU_C6, alpha_au[g] * mu_nh3_au**2) > 0.3)
    check("%s: E_elst/E_disp -> 0 in the tail (|ratio| < 1 %% at R ~ 9 A): there is no 'C_elst' in R^-6" % g,
          max(abs(c[0]) for c in ce) < 0.01)
    if olney_au[g] is not None:
        check("%s: SAPT C6 (a.u.) x Olney (a.u.): agreement to 12 %%" % g, rel(c6 * AU_C6, olney_au[g]) < 0.12,
              "%.2f x %.2f" % (c6 * AU_C6, olney_au[g]))
        check("%s: Pirani (eps Rm^6, eV A^6) converted to a.u. agrees with Olney to 10 %%" % g,
              rel(pirani_eva6[g] * 1e3 * AU_C6, olney_au[g]) < 0.10,
              "%.2f x %.2f a.u." % (pirani_eva6[g] * 1e3 * AU_C6, olney_au[g]))
    control("%s: the C_vdw of Table 3 of the article (%.2f eV A^6) is NOT the asymptotic C6 (%.2f eV A^6)"
            % (g, cvdw_article[g], c6 * EVA6), rel(cvdw_article[g], c6 * EVA6) > 0.25)
print("  C6 table in a.u. (Eh a0^6): gas | C6,disp SAPT | alpha mu^2 | Olney | Pirani eps Rm^6 | C_vdw of the article | C6,disp/Olney")
for g in GASES:
    cdisp = c6s[g]["C6_disp_meVA6"] * AU_C6
    ol = olney_au[g]
    print("    %s | %8.2f | %6.3f | %s | %8.2f | %8.2f | %s" % (g, cdisp, alpha_au[g] * mu_nh3_au**2,
          "%6.2f" % ol if ol else "   ---", pirani_eva6[g] * 1e3 * AU_C6, cvdw_article[g] * 1e3 * AU_C6,
          "%.3f" % (cdisp / ol) if ol else "---"))
note("Site 3 (cos th = 0.377) also carries the odd term; only the mean of opposite sides cancels it.")
note("Table 3 of the article compares C_vdw (eV A^6, fit of the attractive ILJ form in 3.2-9 A, adding C_elst) with Olney (a.u.):")
note("mixed units and a short-range 'effective' C6. In consistent units Pirani ~ Olney ~ SAPT.")

section("4b. The Ne site 2 row of the spreadsheet (C_disp, C_ind, C_elst) is that of He site 2")
he_s2 = (11.11508983446, 0.704444634527713, 1.61351117828453)     # row 113 (He site 2, ILJ fit)
ne_s2 = (11.1150895994394, 0.704445177010246, 1.61351427061949)    # row 130 (Ne site 2, ILJ fit)
check("spreadsheet: C_disp, C_ind, C_elst of Ne site 2 = those of He site 2 (to 1e-5 relative)",
      max(rel(a, b) for a, b in zip(ne_s2, he_s2)) < 1e-5)
he_s2r6 = (1.73148096, 4.29058258)                                 # row 104 (He s2, c/r^6 fit: Cind, Celet)
ne_s2r6 = (1.73148092, 4.29058258)                                 # row 121
check("spreadsheet, c/r^6 fit: C_ind and C_elst of Ne site 2 = those of He site 2", max(rel(a, b) for a, b in zip(ne_s2r6, he_s2r6)) < 1e-6)
note("Origin: the files 'amonia-Ne/.../Sitio2/...' with content identical to He (script 10, section 2). The C_vdw(Ne) = 19.44 of")
note("Table 3 was computed with He site 2 in place of Ne.")

# ------------------------------------------------------------------ 5. write
section("5. Writing data/fits.json")
for g in GASES:
    fits[g].update(c6s[g])
with open(os.path.join(DATA, "fits.json"), "w") as f:
    json.dump({"MEV_CM": MEV_CM, "gases": fits, "level_He": he_level,
               "level": {"Ar": reproduced["Ar mean ILJ (LEVEL input)"].tolist(),
                         "Kr": reproduced["Kr mean ILJ (LEVEL input)"].tolist(),
                         "Ne": reproduced["Ne QZ mean ILJ (top; LEVEL input)"].tolist()}}, f, indent=1)
check("data/fits.json written", True)
summary()
