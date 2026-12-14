"""_harness.py -- checks, constants, and paths shared by the Workflow_NH3Ng scripts.

Log format (same as in our earlier projects):
  [ OK  ] ...   check passed
  [CTRL ] ...   control: a wrong version that MUST fail, and did fail
  [FAIL ] ...   check failed
and, at the end, "SCRIPT SUMMARY: n checks OK, m failures."

Constants: CODATA 2018 (exact in the 2019 SI, except the atomic mass unit).
Working units: R in angstrom, energy in cm^-1, mass in u (dalton), T in K.
"""
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORKFLOW = os.path.dirname(HERE)                              # Workflow_NH3Ng
TOP = os.path.dirname(WORKFLOW)                               # repository root
RAW_DATA = os.path.join(TOP, "Trab_Gn_amonia")                # raw Psi4 curves (not in this repository)
DVRKING = os.environ.get("DVRKING", os.path.join(TOP, "DVRKing"))   # clone of github.com/rafaelfv27/DVRKing
DATA = os.path.join(WORKFLOW, "data")
OUTPUT = os.path.join(WORKFLOW, "output")
FIG = os.path.join(WORKFLOW, "fig")
if DVRKING not in sys.path:
    sys.path.insert(0, DVRKING)

# ---- constants (SI) ----------------------------------------------------
H = 6.62607015e-34            # J s
HBAR = H / (2 * np.pi)
C_CM = 2.99792458e10          # cm/s
KB = 1.380649e-23             # J/K
NA = 6.02214076e23            # 1/mol
EV = 1.602176634e-19          # J
AMU = 1.66053906660e-27       # kg
RGAS = KB * NA                # J/(mol K)
C2 = H * C_CM / KB            # cm K  (second radiation constant, hc/k)
MEV_CM = 1e-3 * EV / (H * C_CM)   # 1 meV in cm^-1 (= 8.065544...)
# hbar^2/(2 u A^2) in cm^-1:  K(mu) = HB2 / mu[u]  is the kinetic factor in cm^-1 A^2
HB2 = HBAR**2 / (2 * AMU * 1e-20) / (H * C_CM)

# masses used in the LEVEL inputs (isotopic averages) -- kept to reproduce them
M_NH3 = 17.0305
M_NG = {"He": 4.002602, "Ne": 20.1797, "Ar": 39.9480, "Kr": 83.7980}
GASES = ("He", "Ne", "Ar", "Kr")


def reduced_mass(gas, m_nh3=M_NH3):
    m = M_NG[gas]
    return m * m_nh3 / (m + m_nh3)


# ---- the wall below the first ab initio point --------------------------
# The exponential that matches value and slope at the first point (Spline without wall=) is well conditioned
# only if that point is already high on the wall: b = -V'/V grows as 1/V(R0). Below WALL_THRESHOLD the wall
# of the ILJ fit of the same curve is used (for He and Ne it agrees with the SAPT2+/aTZ and aQZ points below
# 3.2 A; script 15, section 3).
WALL_THRESHOLD = 100.0    # cm^-1


def spline_with_wall(R, Ecm, ilj=None):
    """(Spline, 'exponential' | 'ILJ') for points R (A), E (cm^-1). ilj: the ILJ fit of the curve (if None,
    one is fitted)."""
    import potentials as P
    R, Ecm = np.asarray(R, float), np.asarray(Ecm, float)
    try:
        sp = P.Spline(R, Ecm)
        if sp.V0 >= WALL_THRESHOLD:
            return sp, "exponential"
    except ValueError:
        pass
    if ilj is None:
        ilj, _ = P.fit_ilj(R, Ecm)
    return P.Spline(R, Ecm, wall=ilj), "ILJ"


def spline_mean(a):
    """The reference isotropic potential (mean of the 3 sites) of one gas of fits.json."""
    import potentials as P
    ilj = P.ILJ(a["ILJ"][0] * MEV_CM, a["ILJ"][1], a["ILJ"][2])
    return spline_with_wall(a["R"], np.array(a["E"]) * MEV_CM, ilj)[0]


def spline_site(a, s):
    """The potential of site s (1, 2, 3) of one gas of fits.json, with the same wall rule."""
    import potentials as P
    w = P.ILJ(a["ILJ_s%d" % s][0] * MEV_CM, a["ILJ_s%d" % s][1], a["ILJ_s%d" % s][2])
    return spline_with_wall(a["R_s%d" % s], np.array(a["E_s%d" % s]) * MEV_CM, w)[0]


# ---- harness -----------------------------------------------------------
_T0 = time.time()
_N = {"ok": 0, "fail": 0}
_FAILURES = []


def check(name, ok, det=""):
    ok = bool(ok)
    _N["ok" if ok else "fail"] += 1
    if not ok:
        _FAILURES.append(name)
    print("  %s %s%s" % ("[ OK  ]" if ok else "[FAIL ]", name, ("   " + det) if det else ""))
    return ok


def control(name, failed, det=""):
    """A wrong version, which MUST fail. Counts as OK if it failed."""
    failed = bool(failed)
    _N["ok" if failed else "fail"] += 1
    if not failed:
        _FAILURES.append("control: " + name)
    print("  %s %s%s" % ("[CTRL ]" if failed else "[FAIL ]", name, ("   " + det) if det else ""))
    return failed


def title(t):
    print("=" * 78)
    print(" " + t)
    print("=" * 78)


def section(t):
    print("\n--- %s ---" % t)


def note(t):
    print("  (i) " + t)


def summary():
    print("\n" + "-" * 78)
    print("SCRIPT SUMMARY: %d checks OK, %d failures.   (%.0f s)"
          % (_N["ok"], _N["fail"], time.time() - _T0))
    if _FAILURES:
        print("FAILURES: " + "; ".join(_FAILURES))
    print("-" * 78)
    sys.stdout.flush()


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-300)
