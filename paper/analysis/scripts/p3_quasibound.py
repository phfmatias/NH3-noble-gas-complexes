#!/usr/bin/env python3
"""p3_quasibound.py -- quasibound (metastable) states and their weight in q (P3, decision 4c).

Same procedure as Workflow_NH3Ng/scripts/12_levels.py (section 4) and 14_partition_thermo.py
(section 2): for each J with a centrifugal barrier, WKB levels (Langer) and phase-shift resonances
(Breit-Wigner widths), paired one to one; position from the phase when resolved, else WKB.
Weight of the quasibound states in q at 30, 90, 200 K: all, tau > 10 ps, tau > 1 ns, and the
change of DeltaG0 if they are counted as complexes.
Validation first: Ar, mean of SAPT0/aQZ, against the workflow (39 states; 33.5 % of q at 90 K).
Output: paper/analysis/data_p3/p3_quasibound.json.
Usage (from paper/analysis): python scripts/p3_quasibound.py
"""
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(ANALYSIS))
WF = os.path.join(ROOT, "Workflow_NH3Ng", "data")
sys.path.insert(0, os.environ.get("DVRKING", os.path.join(ROOT, "DVRKing")))  # clone of github.com/rafaelfv27/DVRKing
import potentials as P      # noqa: E402
import rovib                # noqa: E402
import complexation as CX    # noqa: E402
import scattering                      # noqa: E402

OUT = os.path.join(ANALYSIS, "data_p3")
H, KB, C_CM, EV = 6.62607015e-34, 1.380649e-23, 2.99792458e10, 1.602176634e-19
C2 = H * C_CM / KB
CM = 1e-3 * EV / (H * C_CM)
RGAS = KB * 6.02214076e23
HBAR_CM_PS = 5.308837458876           # tau (ps) = 5.3088 / Gamma (cm-1), as in the workflow
M_NH3 = 17.0305
M_NG = {"He": 4.002602, "Ne": 20.1797, "Ar": 39.9480, "Kr": 83.7980}
XS = [-1.0, 1.0, 0.37688]
GRID = (2.2, 60.0, 1610)
RMIN = 2.2
TS = (30.0, 90.0, 200.0)


def mu(g):
    return M_NG[g] * M_NH3 / (M_NG[g] + M_NH3)


def read_csv(g, name):
    with open(os.path.join(WF, g, name)) as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def spline_with_wall(R, E):
    try:
        sp = P.Spline(R, E)
        if sp.V0 >= 100.0:
            return sp
    except ValueError:
        pass
    ilj, _ = P.fit_ilj(R, E)
    return P.Spline(R, E, wall=ilj)


def potentials(g, met, bas):
    m = read_csv(g, "%s_%s_mean.csv" % (met, bas))
    R = np.array([r["R_angstrom"] for r in m])
    mean = spline_with_wall(R, np.array([r["E_meV"] for r in m]) * CM)
    sites, R0s = [], []
    for s in (1, 2, 3):
        d = read_csv(g, "%s_%s_s%d.csv" % (met, bas, s))
        Rs = np.array([r["R_angstrom"] for r in d])
        sites.append(spline_with_wall(Rs, np.array([r["E_meV"] for r in d]) * CM))
        R0s.append(Rs[0])
    leg = P.LegendreSites(sites, XS, Rlow=max(R0s), wall=mean)
    return dict(mean=mean, V0=leg.component(0))


def quasibound(V, g, lv):
    """List of (J, v, E_wkb, G_wkb, E_phase, G_phase, resolved, barrier, Gamma_used)."""
    m_ = mu(g)
    Jmax_b = max(lv)
    out = []
    J = 1
    while True:
        bar = rovib.effective_barrier(V, m_, J, RMIN, 40.0)
        if bar is None:
            J += 1
            if J > Jmax_b + 60:
                break
            continue
        Rt, Vt = bar
        wkb = scattering.wkb_resonances(V, m_, J, RMIN, 40.0)
        if not wkb and J > Jmax_b + 5:
            break
        ph = scattering.resonance_scan(V, m_, J, 1e-6, Vt * 0.999, RMIN, 40.0, 0.004, npts=300)
        pairs = sorted(((abs(x[0] - Ew), iw, ip) for iw, (v, Ew, Gw) in enumerate(wkb)
                        for ip, x in enumerate(ph) if abs(x[0] - Ew) < max(0.1 * Vt, 5 * Gw)))
        par, used = {}, set()
        for _, iw, ip in pairs:
            if iw not in par and ip not in used:
                par[iw] = ip
                used.add(ip)
        for iw, (v, Ew, Gw) in enumerate(wkb):
            Ep, Gp, res = ph[par[iw]] if iw in par else (np.nan, np.nan, False)
            out.append((J, v, float(Ew), float(Gw), float(Ep), float(Gp), bool(res), float(Vt),
                        float(Gp if res else Gw)))
        J += 1
    return out


def weights(qb, lv, g):
    res = {}
    for T in TS:
        qbnd = CX.partition(lv, T)[0][0]
        Eq = lambda x: x[4] if x[6] else x[2]
        allq = sum((2 * x[0] + 1) * np.exp(-C2 * Eq(x) / T) for x in qb)
        l10 = sum((2 * x[0] + 1) * np.exp(-C2 * Eq(x) / T) for x in qb if HBAR_CM_PS / x[8] > 10.0)
        l1n = sum((2 * x[0] + 1) * np.exp(-C2 * Eq(x) / T) for x in qb if HBAR_CM_PS / x[8] > 1000.0)
        dG = lambda f: -RGAS * T * np.log(1 + f) / 1000     # kJ/mol, if counted as complexes
        res["%.0f" % T] = dict(q_bound=float(qbnd), f_all=float(allq / qbnd), f_10ps=float(l10 / qbnd),
                               f_1ns=float(l1n / qbnd), dG_all=float(dG(allq / qbnd)),
                               dG_10ps=float(dG(l10 / qbnd)), dG_1ns=float(dG(l1n / qbnd)))
    return res


t0 = time.time()
RES = {}
CASES = [("Ar", "sapt0", "aug-cc-pvqz", "mean"),           # validation first
         ("He", "sapt2+", "aug-cc-pv5z", "mean"), ("Ne", "sapt2+", "aug-cc-pv5z", "mean"),
         ("Kr", "sapt2+", "aug-cc-pvqz", "mean"), ("Kr", "sapt0", "aug-cc-pvqz", "mean"),
         ("He", "sapt2+", "aug-cc-pv5z", "V0"), ("Ne", "sapt2+", "aug-cc-pv5z", "V0"),
         ("Ar", "sapt0", "aug-cc-pvqz", "V0"), ("Kr", "sapt2+", "aug-cc-pvqz", "V0")]
for g, met, bas, kind in CASES:
    V = potentials(g, met, bas)[kind]
    lv = rovib.all_levels(V, mu(g), *GRID)
    qb = quasibound(V, g, lv)
    w = weights(qb, lv, g)
    key = "%s|%s|%s|%s" % (g, met, bas, kind)
    RES[key] = dict(n=len(qb), Jrange=[min(x[0] for x in qb), max(x[0] for x in qb)] if qb else None,
                    states=qb, weights=w)
    print("%s: %d quasibound (J %s); weight in q at 30/90/200 K: all %s ; tau>10 ps %s ; tau>1 ns %s ;"
          " dG(90 K, all) %+.3f kJ/mol (%.0f s)"
          % (key, len(qb), RES[key]["Jrange"], " ".join("%.1f%%" % (100 * w[t]["f_all"]) for t in ("30", "90", "200")),
             " ".join("%.1f%%" % (100 * w[t]["f_10ps"]) for t in ("30", "90", "200")),
             " ".join("%.1f%%" % (100 * w[t]["f_1ns"]) for t in ("30", "90", "200")),
             w["90"]["dG_all"], time.time() - t0))
    if key == "Ar|sapt0|aug-cc-pvqz|mean":
        ok = len(qb) == 39 and abs(100 * w["90"]["f_all"] - 33.5) < 0.1
        print("  validation against the workflow (39 states, 33.5 %% at 90 K): %s" % ("OK" if ok else "FAILED"))
        if not ok:
            json.dump(RES, open(os.path.join(OUT, "p3_quasibound.json"), "w"), indent=1)
            sys.exit("validation failed")
    json.dump(RES, open(os.path.join(OUT, "p3_quasibound.json"), "w"), indent=1)
print("done in %.0f s" % (time.time() - t0))
