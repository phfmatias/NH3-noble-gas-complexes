#!/usr/bin/env python3
"""18_dvrking_tests.py -- the test suite of the DVRKing modules (test_vdw.py), in the log format
of the other scripts, and the older tests (test_thermo.py) to show that nothing broke.

  Morse J = 0 exact; Jones series of the classical LJ; quantum hard sphere (delta_0 = -ka, absolute
  branch); Levinson; classical limit of K_c; quantum x classical B + Wigner-Kirkwood.
Usage (from the Workflow_NH3Ng folder):  python scripts/18_dvrking_tests.py > output/18_dvrking_tests.txt
"""
import io
import math
import subprocess
import sys
from contextlib import redirect_stdout

import numpy as np

from _harness import DVRKING, note, summary, section, title, check
import test_vdw as T

title("18 - DVRKING TESTS (public repository, commit 0cc8375)")


def run_test(label, fn):
    """Runs one test of test_vdw.py (which uses assert) and records the result; returns its return value or None."""
    try:
        r = fn()
    except AssertionError as e:
        check(label, False, "AssertionError %s" % (e,))
        return None
    check(label, True)
    return r


section("1. rovib: Morse at J = 0 against the exact formula")
s = run_test("DVR of all J (rovib) reproduces the exact Morse to 1e-8 cm^-1 with a 90 A box", T.test_morse_levels)
print("  " + str(s))

section("2. virial: classical B of LJ against the Jones series (1924)")
s = run_test("B*(T*) of LJ equal to the Jones series to 1e-8 at T* = 0.8; 1; 2; 5", T.test_lj_classical)
print("  " + str(s))

section("3. scattering: hard sphere, delta_0 = -ka exact over many branches of pi")
s = run_test("absolute phase by node counting: hard sphere l = 0 to 1e-5 rad; l = 1, 2, 5 against tan(delta) = jh/nh",
             T.test_hard_sphere_phase)
print("  " + str(s))

section("4. scattering: Levinson's theorem in a Morse with 6 bound states")
s = run_test("delta_0(k -> 0)/pi = number of bound states (to 0.02)", T.test_levinson_morse)
print("  " + str(s))

section("4b. potentials: the Spline wall (wall= always applied; fallback_wall= only without a repulsive point)")
s = run_test("Spline(wall=W) uses W below R0; fallback_wall=W only when the first point is not repulsive",
             T.test_spline_wall)
print("  " + str(s))

section("4c. scattering: Numerov regression at a very high wall (h^2 V/12K > 1)")
s = run_test("absolute delta_l(k) does not depend on R0 (1.7 against 2.4 A) to 1e-8 rad", T.test_numerov_R0_independence)
print("  " + str(s))

section("4e. rovib/scattering: regression of the centrifugal barrier search at high J")
s = run_test("barrier and quasibound states found when the bottom of the effective well lies above U(Rmax)", T.test_barrier_high_J)
print("  " + str(s))

section("4d. virial: quantum hard spheres against the series in Lambda/sigma")
s = run_test("B_qm/B_cl of hard spheres = 1 + (3/4) x + x^2/(2 pi) to 2e-3 (x = 0.13)", T.test_quantum_hard_spheres)
print("  " + str(s))

section("5. complexation: quantum K_c -> classical integral over the bound states (LJ, mu = 100 u)")
res = run_test("quantum / classical K_c within 1 %", T.test_association_classical_limit)
if res:
    print("  " + res[0])

section("6. virial: exact quantum B (Beth-Uhlenbeck) x classical + WK1 + WK2 (LJ, mu = 4 u)")
rows = run_test("test_quantum_B_semiclassical: |(Bq-Bc)/B1 - 1| < 5 % (150-600 K) and |(Bq-Bc-B1)/B2 - 1| < 20 % (150, 300 K)",
                T.test_quantum_B_semiclassical) or []
for (Tk, Bq, Bc, B1, B2, r1, r2) in rows:
    print("  T = %5.0f K: B_qm = %9.4f  B_cl = %9.4f  B_WK1 = %8.4f  B_WK2 = %8.4f  (Bq-Bc)/B1 = %.4f  (Bq-Bc-B1)/B2 = %.3f"
          % (Tk, Bq, Bc, B1, B2, r1, r2))
if rows:
    check("(B_qm - B_cl)/B_WK1 -> 1 as T grows",
          rows[0][5] < rows[1][5] < rows[2][5] and abs(rows[2][5] - 1) < 0.005,
          " -> ".join("%.3f" % r[5] for r in rows))
    check("the remainder (B_qm - B_cl - B_WK1)/B_WK2 lies between 0.9 and 1.1 where B_WK2 is resolved (150 and 300 K)",
          all(0.9 < r[6] < 1.1 for r in rows[:2]), ", ".join("%.3f" % r[6] for r in rows[:2]))
    note("At 600 K B_WK2 = %.1e cm^3/mol (%.2f percent of B_WK1) is at the level of the k-grid error of the quantum B"
         " (~1e-3 cm^3/mol with 500 points): the ratio %.2f there is not informative." % (rows[2][4], 100 * abs(rows[2][4] / rows[2][3]), rows[2][6]))

section("7. The older DVRKing tests (test_thermo.py) still pass")
out = subprocess.run([sys.executable, "test_thermo.py"], cwd=DVRKING, capture_output=True, text=True)
print("  " + out.stdout.strip().replace("\n", "\n  "))
check("test_thermo.py: THERMO OK", "THERMO OK" in out.stdout)
summary()
