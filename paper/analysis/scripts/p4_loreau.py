#!/usr/bin/env python3
"""p4_loreau.py -- P4 of the revision (report 06, Majors 2, 3, 5): the published CCSD(T) surfaces.

Data (read only): the ab initio points deposited with Loreau et al. (2014, NH3-Ar) and Loreau and
van der Avoird (2015, NH3-Ne, NH3-Kr): theta', phi', rho (deg), R' (bohr, origin at N), E (hartree).
theta' = 0 is Ar on the N side (our site 1, lone pair); theta' = 180 the H3 face (our site 2);
phi' = 0 contains one N-H bond, which lies at theta' = rho (our site 3). The NH3 geometry is
the vibrationally averaged one, rho0 = 111.405 deg (a grid value), r0 = 1.9204 a0.
The angular grid is a product quadrature: 11 Gauss-Legendre nodes in cos(theta') and 4 midpoints
in phi' over the C3v sector [0, 60 deg].

For each gas:
  1. exact isotropic term v00(R) by the angular quadrature; validation for Ar against the paper
     (v00 minimum 109.8 cm-1 at 7.23 a0; isotropic jk = 00 levels -91.7, -58.9, -34.1 cm-1);
  2. the three-site construction applied to the surface (sites at theta' = 0, 180, and the N-H
     direction of our geometry): mean and Legendre V0, against v00 (aliasing error);
  3. levels, K, DeltaG0(90 K), classical B12 of v00, V0(3 sites), and mean(3 sites);
  4. classical anisotropic B12 of the full surface (rigid NH3), against B12 of v00 (Jensen), with
     the WK1 correction of v00 as an estimate of the quantum correction;
  5. the anchor: the three site curves of the surface against our SAPT/CCSD(T) site curves.
Output: paper/analysis/data_p3/p4_loreau.json.
Long-range tail: the published C6 of the isotropic term (Loreau and van der Avoird 2015, Table III) is
imposed beyond the last point (the value and slope at 30 a0 are noise-limited).
Usage (from paper/analysis): python scripts/p4_loreau.py <REF folder>   (reads abinitio.txt and the 2015 zip)
"""
import csv
import io
import json
import zipfile
import os
import sys
import time

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.integrate import simpson
from scipy.special import lpmv

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(ANALYSIS))
WF = os.path.join(ROOT, "Workflow_NH3Ng", "data")
sys.path.insert(0, os.environ.get("DVRKING", os.path.join(ROOT, "DVRKing")))  # clone of github.com/rafaelfv27/DVRKing
import potentials as P      # noqa: E402
import rovib                # noqa: E402
import complexation as CX    # noqa: E402
import virial as VI         # noqa: E402

HC = 219474.6313632          # cm-1 per hartree
BOHR = 0.529177210903        # A
CM = 8.0655439               # cm-1 per meV
KB_CM = 0.6950348            # cm-1 / K
NA = 6.02214076e23
RHO0 = 111.405
M_NH3, M_NH3_ISO = 17.0305, 14.0030740 + 3 * 1.00782503
M_NG = {"Ne": 20.1797, "Ar": 39.9480, "Kr": 83.7980}
M_NG_ISO = {"Ne": 19.99244018, "Ar": 39.96238312, "Kr": 83.91149773}
GRID = (2.2, 60.0, 1610)
THETA_NH_OURS = 67.87        # our site 3, from the C3 axis toward the H atoms (cos = 0.37688)
HIER_BASES = {"Ne": ("aug-cc-pvqz", "aug-cc-pv5z"), "Ar": ("aug-cc-pvtz", "aug-cc-pvqz"),
              "Kr": ("aug-cc-pvtz", "aug-cc-pvqz")}
C6_PUB = {"Ne": 24.97, "Ar": 79.86, "Kr": 113.6}     # Eh a0^6, Table III of the 2015 paper
EHA6 = HC * BOHR**6                                  # cm-1 A^6 per Eh a0^6
METHODS = ("sapt0", "sapt2", "sapt2+", "sapt2+(3)", "sapt2+3", "ccsd(t)")


def mu(g, iso=False):
    a, b = (M_NH3_ISO, M_NG_ISO[g]) if iso else (M_NH3, M_NG[g])
    return a * b / (a + b)


def fang(l, m, t, p):
    return lpmv(m, l, np.cos(np.radians(t))) * np.cos(np.radians(m * p))


class Surface:
    """V(R, theta', phi') at rho0 from the deposited points: cubic spline in R at each angular
    node, then a fit of P_l^m(cos theta') cos(m phi') (m = 0, 3, 6, 9; l <= 10) over the 44 nodes."""

    def __init__(self, src):
        d = np.loadtxt(src, skiprows=1)
        d = d[np.abs(d[:, 2] - RHO0) < 1e-3]
        self.th = np.unique(np.round(d[:, 0], 6))
        self.ph = np.unique(np.round(d[:, 1], 6))
        self.Rb = np.unique(d[:, 3])
        self.R = self.Rb * BOHR
        x, w = np.polynomial.legendre.leggauss(len(self.th))
        assert np.allclose(np.sort(np.degrees(np.arccos(x))), self.th, atol=1e-4)
        self.wth = {round(float(np.degrees(np.arccos(xi))), 4): wi for xi, wi in zip(x, w)}
        self.E = np.zeros((len(self.th), len(self.ph), len(self.Rb)))
        for i, t in enumerate(self.th):
            for j, p in enumerate(self.ph):
                e = d[(np.abs(d[:, 0] - t) < 1e-4) & (np.abs(d[:, 1] - p) < 1e-4)]
                e = e[np.argsort(e[:, 3])]
                assert len(e) == len(self.Rb)
                self.E[i, j] = e[:, 4] * HC
        self.lm = [(l, m) for m in (0, 3, 6, 9) for l in range(m, 11)]
        A = np.array([[fang(l, m, t, p) for (l, m) in self.lm] for t in self.th for p in self.ph])
        Y = self.E.reshape(-1, len(self.Rb))
        self.C = np.linalg.lstsq(A, Y, rcond=None)[0]
        self.fit_rms = float(np.sqrt(np.mean((A @ self.C - Y) ** 2, axis=0)).max())
        self.splC = [CubicSpline(self.R, c) for c in self.C]

    def v00_nodes(self):
        """exact isotropic term on the R grid, by the product quadrature."""
        v = np.zeros(len(self.Rb))
        for i, t in enumerate(self.th):
            v += self.wth[round(float(t), 4)] / 2 * self.E[i].mean(axis=0)
        return v

    def V(self, R, t, p):
        R = np.atleast_1d(R)
        return sum(fang(l, m, t, p) * s(R) for (l, m), s in zip(self.lm, self.splC))

    def curve(self, t, p):
        return self.V(self.R, t, p)


def pot(R, E, g):
    """spline of the points, exponential wall (first point high on the wall), published C6 tail"""
    return P.Spline(R, E, c6=C6_PUB[g] * EHA6)


def observables(V, g, iso=False, thermo=True):
    m_ = mu(g, iso)
    lv = rovib.all_levels(V, m_, *GRID)
    out = dict(nv=len(lv.get(0, [])), N=int(sum(len(e) for e in lv.values())), Jmax=max(lv),
               E0=[float(x) for x in lv[0]], dE01=float(lv[1][0] - lv[0][0]) if 1 in lv else None)
    if thermo:
        A = CX.association(lv, np.array([90.0]), m_)
        out["dG90"] = float(A["dG0"][0])
        out["K90"] = float(A["K"][0])
        out["B"] = {"%.2f" % T: float(VI.B_classical(V, T, C6=V.C6, Rt=40.0, lo=0.8, hi=40.0))
                    for T in (100.0, 238.15, 296.15)}
        out["WK1_296"] = float(VI.B_wk(V, 296.15, m_, 1, Rt=40.0, lo=0.8, hi=40.0))
    return out


def minimum(V, lo=2.8, hi=6.0):
    Rm, Vm = V.minimum(lo, hi)
    return float(Rm), float(-Vm)


def B_aniso(S, T, C6_iso, nth=40, nph=12):
    """classical B12 (cm3/mol) of the full surface: angular average of the Mayer function on a grid
    from the angular fit, radial Simpson integration over the data range, analytic C6 tail."""
    beta = 1.0 / (KB_CM * T)
    x, w = np.polynomial.legendre.leggauss(nth)
    phis = (np.arange(nph) + 0.5) * 60.0 / nph
    R = np.linspace(S.R[0], S.R[-1], 6001)
    Ib = np.zeros_like(R)
    for xi, wi in zip(x, w):
        t = np.degrees(np.arccos(xi))
        for p in phis:
            Ib += wi / 2 / nph * np.exp(-beta * np.clip(S.V(R, t, p), -1e4, 1e4))
    val = simpson((Ib - 1.0) * R**2, x=R) - S.R[0] ** 3 / 3.0
    val += VI._tail_mayer(beta, C6_iso, S.R[-1])
    return float(-2.0 * np.pi * NA * val * 1e-24)


def B_iso_same_quadrature(Vfun, R0, RN, T, C6):
    beta = 1.0 / (KB_CM * T)
    R = np.linspace(R0, RN, 6001)
    val = simpson((np.exp(-beta * np.clip(Vfun(R), -1e4, 1e4)) - 1.0) * R**2, x=R) - R0**3 / 3.0
    val += VI._tail_mayer(beta, C6, RN)
    return float(-2.0 * np.pi * NA * val * 1e-24)


def our_sites(g, met, bas):
    out = []
    for s in (1, 2, 3):
        path = os.path.join(WF, g, "%s_%s_s%d.csv" % (met, bas, s))
        if not os.path.exists(path):
            return None
        with open(path) as f:
            rows = list(csv.DictReader(f))
        R = np.array([float(r["R_angstrom"]) for r in rows])
        E = np.array([float(r["E_meV"]) for r in rows]) * CM
        sp = CubicSpline(R, E)
        Rg = np.linspace(R[0], R[-1], 4001)
        i = np.argmin(sp(Rg))
        out.append((float(Rg[i]), float(-sp(Rg[i]))))
    return out


t0 = time.time()
REF = sys.argv[1]
Z = zipfile.ZipFile(os.path.join(REF, "184303_1_supplements.zip"))
paths = {"Ar": os.path.join(REF, "abinitio.txt"),
         "Ne": io.StringIO(Z.read("abinitio_nh3ne.txt").decode()),
         "Kr": io.StringIO(Z.read("abinitio_nh3kr.txt").decode())}
RES = {}
for g in ("Ar", "Ne", "Kr"):
    S = Surface(paths[g])
    r = RES[g] = {"fit_rms_cm": S.fit_rms}
    v00 = S.v00_nodes()
    V00 = pot(S.R, v00, g)
    Rm, De = minimum(V00)
    r["v00"] = dict(De_cm=De, De_meV=De / CM, Rm=Rm, Rm_bohr=Rm / BOHR, C6t=float(V00.C6))
    print("%s: angular fit rms <= %.2e cm-1; v00: %.2f cm-1 (%.3f meV) at %.3f A (%.3f a0); C6t = %.1f cm-1 A^6"
          % (g, S.fit_rms, De, De / CM, Rm, Rm / BOHR, V00.C6), flush=True)
    if g == "Ar":
        iso = observables(V00, g, iso=True, thermo=False)
        print("  validation, isotropic jk = 00 levels (isotopic masses): %s (paper: -91.7, -58.9, -34.1)"
              % " ".join("%.2f" % e for e in iso["E0"][:3]), flush=True)
        r["validation_levels"] = iso["E0"][:3]
        # isotropic term in the center-of-mass frame of 14NH3 (Loreau et al.): R_N = R_cm - d z'
        r0, rho = 1.9204 * BOHR, np.radians(RHO0)
        mH, mN = 1.00782503, 14.0030740
        dcm = -(3 * mH * r0 * np.cos(rho) / (mN + 3 * mH))
        xq, wq = np.polynomial.legendre.leggauss(40)
        phq = (np.arange(12) + 0.5) * 5.0
        Rcm = np.linspace(3.0, 15.0, 601)
        vcm = np.zeros_like(Rcm)
        for xi, wi in zip(xq, wq):
            zN = Rcm * xi - dcm
            RN = np.sqrt((Rcm * np.sqrt(1 - xi**2)) ** 2 + zN**2)
            tN = np.degrees(np.arccos(zN / RN))
            for p_ in phq:
                vcm += wi / 2 / len(phq) * np.array([S.V(np.array([a]), b, p_)[0] for a, b in zip(RN, tN)])
        Vcm = pot(Rcm, vcm, g)
        Rmc, Vmc = Vcm.minimum(3.3, 4.5)
        ecm = rovib.levels_J(Vcm, mu(g, True), 3.0, 60.0, 1500, 0)
        r["validation_cm"] = dict(d=float(dcm), De_cm=float(-Vmc), Rm_bohr=float(Rmc / BOHR), E0=[float(x) for x in ecm[:3]])
        print("  validation, c.m. frame (d = %.4f A): v00 %.2f cm-1 at %.3f a0 (2015 Table III: 111.5 at 7.20);"
              " jk = 00 levels %s (paper: -91.7, -58.9, -34.1)"
              % (dcm, -Vmc, Rmc / BOHR, " ".join("%.2f" % x for x in ecm[:3])), flush=True)
    th3 = 180.0 - THETA_NH_OURS
    sites = [S.curve(0.0, 0.0), S.curve(180.0, 0.0), S.curve(th3, 0.0)]
    xs = np.array([-1.0, 1.0, np.cos(np.radians(THETA_NH_OURS))])
    wV0 = np.linalg.inv(np.polynomial.legendre.legvander(xs, 2))[0]
    mean3 = sum(sites) / 3.0
    V03 = sum(wi * s for wi, s in zip(wV0, sites))
    r["sites"] = [dict(zip(("Rm", "De_cm"), minimum(pot(S.R, s, g)))) for s in sites]
    for name, E in (("mean3", mean3), ("V0_3site", V03)):
        Rx, Dx = minimum(pot(S.R, E, g))
        r[name] = dict(De_cm=Dx, De_meV=Dx / CM, Rm=Rx)
    print("  sites (cm-1 at A): %s" % "; ".join("%.1f at %.3f" % (s["De_cm"], s["Rm"]) for s in r["sites"]))
    print("  three-site mean: %.2f cm-1 at %.3f A; three-site V0: %.2f cm-1 at %.3f A; exact v00: %.2f at %.3f"
          % (r["mean3"]["De_cm"], r["mean3"]["Rm"], r["V0_3site"]["De_cm"], r["V0_3site"]["Rm"], De, Rm),
          flush=True)
    for name, E in (("v00", v00), ("V0_3site", V03), ("mean3", mean3)):
        Vx = pot(S.R, E, g)
        ob = observables(Vx, g)
        obi = observables(Vx, g, iso=True, thermo=False)
        r[name]["obs"] = ob
        r[name]["iso"] = dict(E0=obi["E0"][:3], B0_MHz=obi["dE01"] / 2 * 29979.2458 if obi["dE01"] else None,
                              dE10=obi["E0"][1] - obi["E0"][0] if len(obi["E0"]) > 1 else None, D0=-obi["E0"][0])
        print("  %-8s: nv %d, N %d, E00 %.3f, dG(90) %.3f, B(238.15/296.15) %.2f/%.2f, WK1(296) %.3f;"
              " iso: B0 %.1f MHz, nu_s %.3f, D0 %.3f (%.0f s)"
              % (name, ob["nv"], ob["N"], ob["E0"][0], ob["dG90"], ob["B"]["238.15"], ob["B"]["296.15"],
                 ob["WK1_296"], r[name]["iso"]["B0_MHz"], r[name]["iso"]["dE10"], r[name]["iso"]["D0"],
                 time.time() - t0), flush=True)
    r["Baniso"] = {}
    sp00 = CubicSpline(S.R, v00)
    for T in (238.15, 253.15, 273.15, 296.15):
        ban = B_aniso(S, T, V00.C6)
        bi = B_iso_same_quadrature(sp00, S.R[0], S.R[-1], T, V00.C6)
        bc = B_aniso(S, T, V00.C6, nth=11, nph=4)
        r["Baniso"]["%.2f" % T] = dict(aniso=ban, v00=bi, aniso_coarse=bc)
        print("  B12(%.2f K): full surface %.2f (11x4 grid %.2f); v00 %.2f; difference %.2f cm3/mol"
              % (T, ban, bc, bi, ban - bi), flush=True)
    r["anchor"] = {}
    for bas in HIER_BASES[g]:
        for met in METHODS:
            os_ = our_sites(g, met, bas)
            if os_ is None:
                continue
            rel = [o[1] / s["De_cm"] - 1 for o, s in zip(os_, r["sites"])]
            r["anchor"]["%s|%s" % (met, bas)] = dict(sites=os_, rel=rel)
            print("  anchor %s/%s: site depths %s cm-1 (%s vs CCSD(T) surface)"
                  % (met, bas, " ".join("%.1f" % o[1] for o in os_), " ".join("%+.1f%%" % (100 * x) for x in rel)))
    json.dump(RES, open(os.path.join(ANALYSIS, "data_p3", "p4_loreau.json"), "w"), indent=1)
print("done in %.0f s" % (time.time() - t0))
