#!/usr/bin/env python3
"""p5_quantum_aniso.py -- classical B12 of the full CCSD(T) surfaces (rigid NH3) and its first quantum
correction, including the rotation of NH3 (Pack, J. Chem. Phys. 1983, 78, 7217, Eq. 9).

Eq. 9 of Pack, B^(1) = -(N_A/2)(beta^2/12) <int exp(-beta V) (H0 V) dr>, integrated by parts with H0 the
translation-rotation Hamiltonian of the pair (relative translation, mass mu; NH3 a symmetric top with
rotational constants B = hbar^2/2I_B and C = hbar^2/2I_C), gives the sum of squares
  B^(1) = (N_A beta^3 / 24) int d^3r exp(-beta V) [ K |grad V|^2 + B (l_x V)^2 + B (l_y V)^2 + C (l_z V)^2 ],
K = hbar^2/2mu, r = position of the atom relative to the c.m. of NH3 in the molecular frame (z along C3),
l = r x grad (the rotation of NH3 about its c.m. moves r by the opposite rotation). Parts reported:
  radial      K (dV/dR)^2                 (the Wigner-Kirkwood B_1 when V is isotropic)
  orbital     K |l V|^2 / R^2             (angular part of the relative translation)
  rotational  B (l_x V)^2 + B (l_y V)^2 + C (l_z V)^2
V and its gradient (central differences, h = 1e-4 A) are taken from the angular fit of the surface
(Surface of p4_loreau.py), on a 40 x 12 product grid (Gauss-Legendre in cos theta over the sphere,
midpoints in phi over the C3v sector) and a uniform radial grid; the classical B12 uses the same grid,
with the analytic C6 tail of the isotropic term beyond the last radial point.
Checks (printed): a potential isotropic about N gives rot/(radial + orbital) = (2/3) B d^2 / K, with d the
N-c.m. distance, and radial + orbital = B_1 of DVRKing; for Ar, refitting with l <= 8, h = 1e-3 A, and a
60 x 24 grid with twice the radial points change the parts by less than 2e-4 cm3/mol (scratch run of
2026-12-10, l <= 8 and grid repeated here for 296.15 K).
Surfaces: Ne, Ar, Kr, Loreau et al. (R from N, rho0 = 111.405 deg, r(NH) = 1.9204 a0); He, Gubbels et al.
(R from the c.m., data_p3/gubbels_rho111405.txt from p5_gubbels.py, r(NH) = 1.9099 a0).
Output: paper/analysis/data_p3/p5_quantum_aniso.json.
Usage (from paper/analysis): python scripts/p5_quantum_aniso.py <REF folder>
"""
import io
import json
import os
import sys
import time
import zipfile

import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.dirname(HERE)
src = open(os.path.join(HERE, "p4_reference.py"), encoding="utf-8").read().split("REF = sys.argv[1]")[0]
ns = {"__file__": os.path.join(HERE, "p4_reference.py")}
exec(compile(src, "p4_reference_defs", "exec"), ns)
Surface, BOHR, RHO0, mu, VI, P = ns["Surface"], ns["BOHR"], ns["RHO0"], ns["mu"], ns["VI"], ns["P"]
C6_PUB, EHA6, v00_cm, fang = ns["C6_PUB"], ns["EHA6"], ns["v00_cm"], ns["ns"]["fang"]
NA = 6.02214076e23
KB_CM = 0.6950348
KF = 16.857629                  # hbar^2/2 in cm-1 u A^2
MH, MN = 1.00782503, 14.0030740
TT = [100.0, 200.0, 220.0, 238.15, 253.15, 273.15, 296.15, 320.0, 350.0, 400.0]


def top(r0_bohr):
    """rotational constants B, C (cm-1) of 14NH3 and the N-c.m. distance d (A) at rho0."""
    r0, rho = r0_bohr * BOHR, np.radians(RHO0)
    zcm = 3 * MH * r0 * np.cos(rho) / (MN + 3 * MH)          # c.m. on the C3 axis, N at the origin
    IC = 3 * MH * (r0 * np.sin(rho)) ** 2
    IB = MN * zcm**2 + 3 * MH * (r0 * np.cos(rho) - zcm) ** 2 + 1.5 * MH * (r0 * np.sin(rho)) ** 2
    return KF / IB, KF / IC, -zcm


def field(Vfun, R, nth=40, nph=12, h=1e-4):
    """per orientation: weight, V, (dV/dR)^2, |l V|^2/R^2, (l_x V)^2 + (l_y V)^2, (l_z V)^2."""
    xg, wg = np.polynomial.legendre.leggauss(nth)
    phis = np.radians((np.arange(nph) + 0.5) * 60.0 / nph)
    out = []
    for xi, wi in zip(xg, wg):
        st = np.sqrt(1 - xi * xi)
        for p in phis:
            u = (st * np.cos(p), st * np.sin(p), xi)
            x, y, z = R * u[0], R * u[1], R * u[2]
            V = Vfun(x, y, z)
            g = [(Vfun(x + h * (i == 0), y + h * (i == 1), z + h * (i == 2))
                  - Vfun(x - h * (i == 0), y - h * (i == 1), z - h * (i == 2))) / (2 * h) for i in range(3)]
            gr = g[0] * u[0] + g[1] * u[1] + g[2] * u[2]
            lx, ly, lz = y * g[2] - z * g[1], z * g[0] - x * g[2], x * g[1] - y * g[0]
            out.append((wi / 2 / nph, V, gr**2, (lx**2 + ly**2 + lz**2) / R**2, lx**2 + ly**2, lz**2))
    return out


def evaluate(F, R, T, K, Bc, Cc, C6):
    """classical B12 and the parts of B^(1) (cm3/mol) at T."""
    beta = 1.0 / (KB_CM * T)
    may = np.zeros_like(R)
    acc = np.zeros((4, len(R)))
    for w, V, a, b, c, d in F:
        e = w * np.exp(-beta * np.clip(V, -1e4, 1e4))
        may += e
        acc += e * np.array([K * a, K * b, Bc * c, Cc * d])
    val = simpson((may - 1.0) * R**2, x=R) - R[0] ** 3 / 3.0 + VI._tail_mayer(beta, C6, R[-1])
    bcl = -2.0 * np.pi * NA * val * 1e-24
    q = NA * beta**3 / 24 * 4 * np.pi * 1e-24 * simpson(acc * R**2, x=R, axis=1)
    return dict(Bcl_an=float(bcl), radial=float(q[0]), orbital=float(q[1]), rotB=float(q[2]), rotC=float(q[3]),
                trans=float(q[0] + q[1]), rot=float(q[2] + q[3]), total=float(q.sum()))


def surf_fun(S, d):
    """V(x, y, z) with (x, y, z) from the c.m. (A); the surface is about a point d below the c.m. on the
    C3 axis (d = 0: data already about the c.m.; d > 0: data about N)."""
    def Vf(x, y, z):
        zs = z - d
        Rs = np.sqrt(x * x + y * y + zs * zs)
        return S.V(Rs, np.degrees(np.arccos(np.clip(zs / Rs, -1, 1))), np.degrees(np.arctan2(y, x)))
    return Vf


def refit(S, lmax):
    S.lm = [(l, m) for m in (0, 3, 6, 9) for l in range(m, lmax + 1)]
    A = np.array([[fang(l, m, t, p) for (l, m) in S.lm] for t in S.th for p in S.ph])
    S.C = np.linalg.lstsq(A, S.E.reshape(-1, len(S.Rb)), rcond=None)[0]
    S.splC = [CubicSpline(S.R, c) for c in S.C]


t0 = time.time()
REF = sys.argv[1]
Z = zipfile.ZipFile(os.path.join(REF, "184303_1_supplements.zip"))
G = json.load(open(os.path.join(ANALYSIS, "data_p3", "p5_gubbels.json")))
SURF = {"Ar": (os.path.join(REF, "abinitio.txt"), 1.9204, True, C6_PUB["Ar"] * EHA6),
        "Ne": (io.StringIO(Z.read("abinitio_nh3ne.txt").decode()), 1.9204, True, C6_PUB["Ne"] * EHA6),
        "Kr": (io.StringIO(Z.read("abinitio_nh3kr.txt").decode()), 1.9204, True, C6_PUB["Kr"] * EHA6),
        "He": (os.path.join(ANALYSIS, "data_p3", "gubbels_rho111405.txt"), 1.9099, False, G["v00"]["rho0"]["C6"] * EHA6)}
OUT = {"T": TT}
for g, (path, r0, about_N, C6) in SURF.items():
    S = Surface(path)
    Bc, Cc, dN = top(r0)
    d = dN if about_N else 0.0
    K = KF / mu(g)
    Rmax = min(S.R[-1] - d - 0.01, 25.0)
    R = np.arange(S.R[0] + d + 0.01, Rmax, 0.01)
    F = field(surf_fun(S, d), R)
    o = OUT[g] = dict(B=Bc, C=Cc, d=dN, K=K, R=[float(R[0]), float(R[-1])],
                      res={"%.2f" % T: evaluate(F, R, T, K, Bc, Cc, C6) for T in TT})
    r = o["res"]["296.15"]
    print("%s: B %.3f C %.3f cm-1, d %.4f A; 296.15 K: Bcl_an %.2f; radial %.4f orbital %.4f rotB %.4f rotC %.4f;"
          " trans %.4f rot %.4f total %.4f cm3/mol (%.0f s)"
          % (g, Bc, Cc, dN, r["Bcl_an"], r["radial"], r["orbital"], r["rotB"], r["rotC"], r["trans"], r["rot"],
             r["total"], time.time() - t0), flush=True)
    if g == "Ar":
        # check 1: potential isotropic about N (v00 of the surface, centred on N)
        Rc, vc = v00_cm(S)
        sp = CubicSpline(Rc, vc)
        Viso = lambda x, y, z: sp(np.clip(np.sqrt(x * x + y * y + (z - dN) ** 2), Rc[0], Rc[-1]))
        Ri = np.arange(Rc[0] + dN + 0.01, Rc[-1] - dN - 0.01, 0.01)
        c = evaluate(field(Viso, Ri), Ri, 296.15, K, Bc, Cc, C6)
        Vs = P.Spline(Rc, vc, c6=C6)
        o["check_isotropic_N"] = dict(c, expected_ratio=float(2 / 3 * Bc * dN**2 / K),
                                      WK1_shifted=float(VI.B_wk(Vs, 296.15, mu(g), 1, Rt=40.0, lo=0.8, hi=40.0)))
        print("  check (isotropic about N): rot/trans %.5f, expected %.5f; rotC %.1e; trans %.4f vs B_1 %.4f"
              % (c["rot"] / c["trans"], o["check_isotropic_N"]["expected_ratio"], c["rotC"], c["trans"],
                 o["check_isotropic_N"]["WK1_shifted"]), flush=True)
        # check 2: angular fit l <= 8 and a finer grid, 296.15 K
        refit(S, 8)
        c8 = evaluate(field(surf_fun(S, d), R), R, 296.15, K, Bc, Cc, C6)
        refit(S, 10)
        Rf = np.arange(S.R[0] + d + 0.01, Rmax, 0.005)
        cf = evaluate(field(surf_fun(S, d), Rf, nth=60, nph=24), Rf, 296.15, K, Bc, Cc, C6)
        o["check_l8"], o["check_fine"] = c8, cf
        print("  check l <= 8: trans %.4f rot %.4f; 60x24, dR 0.005: trans %.4f rot %.4f, Bcl_an %.3f (%.0f s)"
              % (c8["trans"], c8["rot"], cf["trans"], cf["rot"], cf["Bcl_an"], time.time() - t0), flush=True)
    json.dump(OUT, open(os.path.join(ANALYSIS, "data_p3", "p5_quantum_aniso.json"), "w"), indent=1)
for g in ("He", "Ne", "Ar", "Kr"):
    print(g, " ".join("%s: an %.2f, trans %.3f, rot %.3f" % (T, v["Bcl_an"], v["trans"], v["rot"])
                      for T, v in OUT[g]["res"].items() if T in ("100.00", "238.15", "296.15")))
print("done (%.0f s)" % (time.time() - t0))
