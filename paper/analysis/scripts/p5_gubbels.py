#!/usr/bin/env python3
"""p5_gubbels.py -- NH3-He reference potential: the CCSD(T) surface of Gubbels et al. (2012), evaluated
with the authors' FORTRAN 77 routine (supplementary material, REF/074301_1_supplements.zip).

Coordinates of the routine: R from the center of mass of NH3 (a0); theta from the C3 axis, theta = 0 on
the N side; phi = 0 in the plane of one N-H bond; umbrella angle rho (deg) between the C3 axis and the
N-H bonds, with the N-H length fixed at 1.9099 a0; V in cm-1. Checked here:
  1. the test point of the routine (-35.04088154834608 cm-1);
  2. the minimum at rho_e = 112.15 deg (paper: -35.08 cm-1 at 6.095 a0, theta 89.0 deg);
  3. the isotropic term at rho_e against Table III of Loreau and van der Avoird (2015):
     Rm 6.83 a0, eps 19.17 cm-1, C6 11.61 Eh a0^6.
Reference geometry: rho0 = 111.405 deg, the vibrationally averaged value of the Ne, Ar and Kr surfaces.
The routine is evaluated on the 11 x 4 product grid of those surfaces (Gauss-Legendre in cos theta,
midpoints in phi over [0, 60 deg]), on which its l <= 10 angular expansion is integrated exactly.
Output:
  data_p3/gubbels_rho111405.txt  the fit at rho0 on the angular nodes, in the format of the Loreau files
                                 (theta, phi, rho, R in a0 from the c.m., E in hartree);
  data_p3/p5_gubbels.json        validation, v00 (c.m. and N frames), C6, sites, aliasing, anchor.
Needs gfortran on the PATH. Usage (from paper/analysis): python scripts/p5_gubbels.py <REF folder>
"""
import json
import os
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
from scipy.interpolate import CubicSpline

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.dirname(HERE)
src = open(os.path.join(HERE, "p4_loreau.py"), encoding="utf-8").read().split("t0 = time.time()\nREF")[0]
ns = {"__file__": os.path.join(HERE, "p4_loreau.py")}
exec(compile(src, "p4_loreau_defs", "exec"), ns)
HC, BOHR, CM, our_sites, METHODS = ns["HC"], ns["BOHR"], ns["CM"], ns["our_sites"], ns["METHODS"]
THETA_NH_OURS = ns["THETA_NH_OURS"]

RHO0, RHOE = 111.405, 112.15
R0_NH = 1.9099                      # a0, fixed in the fit
MH, MN = 1.00782503, 14.0030740
DRIVER = """      program driver
      implicit real*8 (a-h,o-z)
   10 read(*,*,end=20) r, t, p, rho
      call potential(r, t, p, rho, pot)
      write(*,'(es24.16)') pot
      goto 10
   20 end
"""


def build(ref):
    tmp = tempfile.mkdtemp(prefix="gubbels_")
    with zipfile.ZipFile(os.path.join(ref, "074301_1_supplements.zip")) as z:
        open(os.path.join(tmp, "POTENTIAL.f"), "wb").write(z.read("POTENTIAL.f"))
    open(os.path.join(tmp, "driver.f"), "w").write(DRIVER)
    exe = os.path.join(tmp, "gubbels.exe")
    subprocess.run(["gfortran", "-O2", "-std=legacy", "-w", "-o", exe, "driver.f", "POTENTIAL.f"],
                   cwd=tmp, check=True)
    return exe


def evaluate(exe, R, t, p, rho):
    """V (cm-1) at R (a0), theta, phi, rho (deg); arrays broadcast."""
    R, t, p, rho = np.broadcast_arrays(*(np.asarray(x, float) for x in (R, t, p, rho)))
    inp = "\n".join("%.10f %.10f %.10f %.10f" % q for q in zip(R.ravel(), t.ravel(), p.ravel(), rho.ravel()))
    out = subprocess.run([exe], input=inp + "\n", capture_output=True, text=True, check=True).stdout
    v = np.array([float(x) for x in out.split() if not x.startswith("Warn")])
    assert v.size == R.size, "routine output does not match the input"
    return v.reshape(R.shape)


def d_cm(rho):
    """distance (a0) from the c.m. of 14NH3 to N, along the C3 axis toward the N side."""
    return -3 * MH * R0_NH * np.cos(np.radians(rho)) / (MN + 3 * MH)


def nodes():
    x, w = np.polynomial.legendre.leggauss(11)
    o = np.argsort(-x)                  # theta ascending
    return np.degrees(np.arccos(x[o])), w[o], (np.arange(4) + 0.5) * 15.0


def v00_cm(exe, R, rho):
    th, wt, ph = nodes()
    T, Pp, RR = np.meshgrid(th, ph, R, indexing="ij")
    V = evaluate(exe, RR, T, Pp, rho)
    return (wt[:, None] * V.mean(axis=1)).sum(axis=0) / 2, V


def nframe_to_cm(RN, tN, rho):
    """N-frame point (RN in a0, polar angle tN from the C3 axis on the N side) -> c.m.-frame R, theta."""
    z = RN * np.cos(np.radians(tN)) + d_cm(rho)
    x = RN * np.sin(np.radians(tN))
    Rc = np.hypot(x, z)
    return Rc, np.degrees(np.arccos(np.clip(z / Rc, -1, 1)))


def minimum(R, V):
    sp = CubicSpline(R, V)
    Rg = np.linspace(R[0], R[-1], 20001)
    i = np.argmin(sp(Rg))
    return float(Rg[i]), float(-sp(Rg[i]))


def c6_fit(R, v):
    """-v R^6 = C6 + C8/R^2 on the given range (a0, cm-1) -> C6, C8 in Eh a0^6, Eh a0^8."""
    A = np.vstack([np.ones_like(R), R**-2]).T
    c6, c8 = np.linalg.lstsq(A, -v * R**6, rcond=None)[0]
    return float(c6 / HC), float(c8 / HC)


REF = sys.argv[1]
exe = build(REF)
OUT = {}
test = float(evaluate(exe, 6.09, 89.1, 61.4, 112.15))
OUT["test"] = test
assert abs(test - (-35.04088154834608)) < 1e-8, test
print("test point: %.11f cm-1 (routine header: -35.04088154834608)" % test, flush=True)

# 2. minimum at rho_e: coarse search over the whole angular range, then refinement
Rg, tg, pg = np.arange(5.5, 7.01, 0.05), np.arange(0.0, 180.1, 2.0), np.arange(0.0, 60.1, 5.0)
RR, TT, PP = np.meshgrid(Rg, tg, pg, indexing="ij")
V = evaluate(exe, RR, TT, PP, RHOE)
i = np.unravel_index(np.argmin(V), V.shape)
R1, t1, p1 = Rg[i[0]], tg[i[1]], pg[i[2]]
Rg, tg, pg = np.arange(R1 - 0.06, R1 + 0.0601, 0.0025), np.arange(t1 - 2, t1 + 2.001, 0.05), \
    np.clip(np.arange(p1 - 4, p1 + 4.01, 0.5), 0, 60)
RR, TT, PP = np.meshgrid(Rg, tg, np.unique(pg), indexing="ij")
V = evaluate(exe, RR, TT, PP, RHOE)
i = np.unravel_index(np.argmin(V), V.shape)
OUT["min_rhoe"] = dict(V=float(V[i]), R_a0=float(RR[i]), theta=float(TT[i]), phi=float(PP[i]))
print("minimum at rho_e: %.3f cm-1 at R = %.4f a0, theta = %.2f, phi = %.1f (paper: -35.08, 6.095, 89.0)"
      % (V[i], RR[i], TT[i], PP[i]), flush=True)

# 3. isotropic term (c.m. frame) at rho_e and rho0; C6 from the long range of the fit
Rd = np.concatenate([np.arange(4.0, 30.0, 0.05), np.arange(30.0, 76.01, 1.0)])
iso = {}
for tag, rho in (("rhoe", RHOE), ("rho0", RHO0)):
    v, Vn = v00_cm(exe, Rd, rho)
    Rm, eps = minimum(Rd[(Rd > 5.0) & (Rd < 9.0)], v[(Rd > 5.0) & (Rd < 9.0)])
    c6, c8 = c6_fit(Rd[Rd >= 30.0], v[Rd >= 30.0])
    c6b, _ = c6_fit(Rd[(Rd >= 20.0) & (Rd < 40.0)], v[(Rd >= 20.0) & (Rd < 40.0)])
    iso[tag] = dict(rho=rho, Rm_a0=Rm, Rm=Rm * BOHR, eps_cm=eps, C6=c6, C8=c8, C6_20_40=c6b,
                    v_at_4a0=float(v[0]), d_cm_a0=float(d_cm(rho)))
    print("v00 (c.m.) at rho = %.3f: eps = %.3f cm-1 at Rm = %.3f a0 (%.4f A); C6 = %.3f Eh a0^6 (30-76 a0),"
          " %.3f (20-40 a0); C8 = %.0f; v00(4 a0) = %.0f cm-1"
          % (rho, eps, Rm, Rm * BOHR, c6, c6b, c8, v[0]), flush=True)
    if tag == "rho0":
        V0nodes, v0 = Vn, v
print("  Loreau and van der Avoird (2015), Table III, He: Rm 6.83 a0, eps 19.17 cm-1, C6 11.61 Eh a0^6;"
      " Gubbels (2012): C6 = 39.6 Eh a0^6", flush=True)
OUT["v00"] = iso
th, wt, ph = nodes()
with open(os.path.join(ANALYSIS, "data_p3", "gubbels_rho111405.txt"), "w") as f:
    f.write("theta(deg) phi(deg) rho(deg) Rcm(a0) E(hartree)  # Gubbels et al. 2012 fit at rho0, c.m. frame\n")
    for a, t in enumerate(th):
        for b, p in enumerate(ph):
            for k, r in enumerate(Rd):
                f.write("%.8f %.4f %.3f %.4f %.12e\n" % (t, p, RHO0, r, V0nodes[a, b, k] / HC))
OUT["grid_v00_rho0"] = dict(R=[float(x * BOHR) for x in Rd], V=[float(x) for x in v0])

# 4. N frame: isotropic term about N, the three sites of our curves, aliasing
RN = np.arange(2.2, 15.0001, 0.01) / BOHR
RN = RN[nframe_to_cm(RN, 0.0, RHO0)[0] >= 4.0]
RN = RN[nframe_to_cm(RN, 180.0, RHO0)[0] >= 4.0]
xq, wq = np.polynomial.legendre.leggauss(40)
phq = (np.arange(12) + 0.5) * 5.0
vN = np.zeros_like(RN)
for xi, wi in zip(xq, wq):
    Rc, tc = nframe_to_cm(RN, np.degrees(np.arccos(xi)), RHO0)
    for p in phq:
        vN += wi / 2 / len(phq) * evaluate(exe, Rc, tc, p, RHO0)
sites = []
for tN in (0.0, 180.0, 180.0 - THETA_NH_OURS):
    Rc, tc = nframe_to_cm(RN, tN, RHO0)
    sites.append(evaluate(exe, Rc, tc, 0.0, RHO0))
xs = np.array([-1.0, 1.0, np.cos(np.radians(THETA_NH_OURS))])
wV0 = np.linalg.inv(np.polynomial.legendre.legvander(xs, 2))[0]
RA = RN * BOHR
OUT["sites"] = [dict(zip(("Rm", "De_cm"), minimum(RA, s))) for s in sites]
OUT["mean3"] = dict(zip(("Rm", "De_cm"), minimum(RA, sum(sites) / 3)))
OUT["V0_3site"] = dict(zip(("Rm", "De_cm"), minimum(RA, sum(w * s for w, s in zip(wV0, sites)))))
OUT["v00_N"] = dict(zip(("Rm", "De_cm"), minimum(RA, vN)))
OUT["N_curves"] = dict(R=[float(x) for x in RA], v00=[float(x) for x in vN],
                       mean3=[float(x) for x in sum(sites) / 3],
                       V0_3site=[float(x) for x in sum(w * s for w, s in zip(wV0, sites))],
                       sites=[[float(x) for x in s] for s in sites])
print("N frame: sites %s; three-site mean %.2f cm-1 at %.3f A; three-site V0 %.2f at %.3f; exact v00 %.2f at %.3f"
      % ("; ".join("%.2f at %.3f" % (s["De_cm"], s["Rm"]) for s in OUT["sites"]), OUT["mean3"]["De_cm"],
         OUT["mean3"]["Rm"], OUT["V0_3site"]["De_cm"], OUT["V0_3site"]["Rm"], OUT["v00_N"]["De_cm"],
         OUT["v00_N"]["Rm"]), flush=True)

# 5. anchor: our site curves against those of the surface
OUT["anchor"] = {}
for bas in ("aug-cc-pvqz", "aug-cc-pv5z"):
    for met in METHODS:
        os_ = our_sites("He", met, bas)
        if os_ is None:
            continue
        rel = [o[1] / s["De_cm"] - 1 for o, s in zip(os_, OUT["sites"])]
        OUT["anchor"]["%s|%s" % (met, bas)] = dict(sites=os_, rel=rel)
        print("  anchor %s/%s: site depths %s cm-1 (%s)" % (met, bas, " ".join("%.2f" % o[1] for o in os_),
              " ".join("%+.1f%%" % (100 * x) for x in rel)), flush=True)
json.dump(OUT, open(os.path.join(ANALYSIS, "data_p3", "p5_gubbels.json"), "w"), indent=1)
print("done")
