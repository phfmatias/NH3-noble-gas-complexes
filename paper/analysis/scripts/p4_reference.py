#!/usr/bin/env python3
"""p4_reference.py -- option (d) of 2026-12-10: the isotropic term v00 of the published CCSD(T)
surfaces (Loreau et al. 2014; Loreau and van der Avoird 2015) as the reference potential of
NH3-Ne, NH3-Ar and NH3-Kr, propagated through the whole chain (bound states only for K).

Frames: v00 in the center-of-mass frame of NH3 (as in the papers; R = distance from the c.m.)
and in the N frame (R from N, as in our three-site curves). He: SAPT2+/aug-cc-pV5Z, Legendre V0
(no CCSD(T) surface in REF/ yet).
Per potential: De, Rm; bound states (2.2-60 A, 1610 points); Dunham constants; Le Roy-Bernstein v_D;
thermodynamics (q, K, dG0, dH0, dS0, T*); bound fraction; populations; J <= 1 truncation; closed
forms; classical B12 with WK1/WK2 on a temperature grid; Boyle temperature; bound part; quantum B12
(Beth-Uhlenbeck) at selected temperatures; quasibound weight in q (budget only); isotopic masses
(B0, stretch, D0).
He (added 2026-12-10, after the supplementary material of Gubbels et al. 2012 was added to REF/): v00 of
their CCSD(T) surface at rho0 = 111.405 deg, from data_p3/p5_gubbels.json (run p5_gubbels.py first), in
the c.m. frame (reference, key He|cm) and, for the budget and the aliasing table, about N (He|N) with the
three-site constructions applied to the surface (He|V0_3site, He|mean3). The SAPT2+/aug-cc-pV5Z
Legendre V0 (He|V0) is kept for comparison.
Output: paper/analysis/data_p3/p4_reference.json.
Usage (from paper/analysis): python scripts/p4_reference.py <REF folder> [key ...]
  with keys (e.g. He|cm He|N), only those entries are recomputed and merged into the existing JSON.
"""
import csv
import io
import json
import os
import sys
import time
import zipfile

import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(ANALYSIS))
src = open(os.path.join(HERE, "p4_loreau.py"), encoding="utf-8").read().split("t0 = time.time()\nREF")[0]
ns = {"__file__": os.path.join(HERE, "p4_loreau.py")}
exec(compile(src, "p4_loreau_defs", "exec"), ns)          # Surface, fang, constants, DVRKing modules
Surface, P, rovib, CX, VI = ns["Surface"], ns["P"], ns["rovib"], ns["CX"], ns["VI"]
BOHR, CM, EHA6, C6_PUB, RHO0 = ns["BOHR"], ns["CM"], ns["EHA6"], ns["C6_PUB"], ns["RHO0"]
import scattering                     # noqa: E402  (DVRKing; path set by the p4_loreau definitions)

NA = 6.02214076e23
C2 = 1.438776877
RG = 8.314462618e-3                    # kJ/(mol K)
MHZ = 29979.2458
HBAR_CM_PS = 5.308837458876
M_NH3, M_NH3_ISO = 17.0305, 14.0030740 + 3 * 1.00782503
M_NG = {"He": 4.002602, "Ne": 20.1797, "Ar": 39.9480, "Kr": 83.7980}
M_NG_ISO = {"He": 4.00260325, "Ne": 19.99244018, "Ar": 39.96238312, "Kr": 83.91149773}
GRID = (2.2, 60.0, 1610)
TG = [30.0, 60.0, 90.0, 120.0, 150.0, 200.0, 298.15]
TB = [50.0, 75.0, 100.0, 150.0, 200.0, 238.15, 253.15, 273.15, 296.15, 400.0, 500.0, 700.0, 1000.0]
TQ = {"He": (50.0, 100.0, 200.0, 296.15), "Ne": (100.0, 296.15), "Ar": (238.15, 296.15), "Kr": (296.15,)}


def mu(g, iso=False):
    a, b = (M_NH3_ISO, M_NG_ISO[g]) if iso else (M_NH3, M_NG[g])
    return a * b / (a + b)


def v00_cm(S):
    """isotropic term in the c.m. frame of 14NH3 (r0, rho0 of the surface)."""
    r0, rho = 1.9204 * BOHR, np.radians(RHO0)
    mH, mN = 1.00782503, 14.0030740
    d = -(3 * mH * r0 * np.cos(rho) / (mN + 3 * mH))
    R = np.arange(S.R[0] + d + 0.01, S.R[-1] - d - 0.01, 0.02)
    x, w = np.polynomial.legendre.leggauss(40)
    phis = (np.arange(12) + 0.5) * 5.0
    v = np.zeros_like(R)
    for xi, wi in zip(x, w):
        zN = R * xi - d
        RN = np.sqrt((R * np.sqrt(1 - xi**2)) ** 2 + zN**2)
        tN = np.degrees(np.arccos(zN / RN))
        for p in phis:
            v += wi / 2 / len(phis) * S.V(RN, tN, p)
    return R, v


def dunham(lv):
    if len(lv.get(0, [])) < 4 or len(lv.get(1, [])) < 3:
        return None
    e0, e1 = lv[0], lv[1]
    d1, d2, d3 = e0[1] - e0[0], e0[2] - e0[0], e0[3] - e0[0]
    D1, D2 = e1[1] - e1[0], e1[2] - e1[0]
    wy = (3 * d1 - 3 * d2 + d3) / 6
    wx = (13 * d1 - 11 * d2 + 3 * d3) / 4
    we = (141 * d1 - 93 * d2 + 23 * d3) / 24
    ae = (-12 * D1 + 4 * D2 + 4 * we - 23 * wy) / 8
    ge = (-2 * D1 + D2 + 2 * wx - 9 * wy) / 4
    Be = 0.5 * (e1[0] - e0[0]) + 0.5 * ae - 0.25 * ge
    return dict(we=float(we), wexe=float(wx), weye=float(wy), ae=float(ae), ge=float(ge), Be=float(Be))


SMUL = lambda x: 1 / x + 1 / 3 + x / 15 + 4 * x**2 / 315 + x**3 / 315


def closed_forms(lv, c, T):
    """ratios Q1..Q6 / direct sum (both from E(0,0)), as in figures_en.py and SI section S7."""
    E00 = lv[0][0]
    qd = sum((2 * J + 1) * np.exp(-C2 * (e - E00) / T).sum() for J, e in lv.items())
    qn = sum(np.exp(-C2 * (e - E00) / T).sum() for J, e in lv.items())
    we, wx, wy, ae, ge, Be = (c[k] for k in ("we", "wexe", "weye", "ae", "ge", "Be"))
    G3 = lambda v: we * (v + .5) - wx * (v + .5)**2 + wy * (v + .5)**3
    G2 = lambda v: we * (v + .5) - wx * (v + .5)**2
    vmax = 0
    while G3(vmax + 1) > G3(vmax) and vmax < 60:
        vmax += 1
    B = lambda v: Be - ae * (v + .5)
    w3 = lambda v: np.exp(-C2 * (G3(v) - G3(0)) / T)
    w2 = lambda v: np.exp(-C2 * (G2(v) - G2(0)) / T)
    qv = lambda w_: 1 / (1 - np.exp(-C2 * w_ / T))
    vs = range(vmax + 1)
    Q = {"Q1": sum(w3(v) * SMUL(C2 * B(v) / T) for v in vs),
         "Q2": T / (C2 * Be) * sum(w3(v) for v in vs),
         "Q3": sum(w2(v) * (T / (C2 * Be)) * (1 + (ae / Be) * (v + .5) * (1 - np.exp(-C2 * G2(v) / T))) for v in vs),
         "Q4": sum(w2(v) * (1 / 3 + T / (C2 * B(v)) + C2 * B(v) / (15 * T)
                            + 8 * Be**3 * T**2 / (C2**2 * we**2 * B(v)**3)) for v in vs),
         "Q5": qv(we - wx) * SMUL(C2 * (Be - ae / 2) / T),
         "Q6": qv(we) * SMUL(C2 * Be / T),
         "no2J+1": qn}
    return {k: float(v / qd) for k, v in Q.items()}


def quasibound(V, g, lv):
    m_ = mu(g)
    out, J = [], 1
    Jmax_b = max(lv)
    while True:
        bar = rovib.effective_barrier(V, m_, J, 2.2, 40.0)
        if bar is None:
            J += 1
            if J > Jmax_b + 60:
                break
            continue
        Rt, Vt = bar
        wkb = scattering.wkb_resonances(V, m_, J, 2.2, 40.0)
        if not wkb and J > Jmax_b + 5:
            break
        ph = scattering.resonance_scan(V, m_, J, 1e-6, Vt * 0.999, 2.2, 40.0, 0.004, npts=300)
        pairs = sorted(((abs(x[0] - Ew), iw, ip) for iw, (v, Ew, Gw) in enumerate(wkb)
                        for ip, x in enumerate(ph) if abs(x[0] - Ew) < max(0.1 * Vt, 5 * Gw)))
        par, used = {}, set()
        for _, iw, ip in pairs:
            if iw not in par and ip not in used:
                par[iw] = ip
                used.add(ip)
        for iw, (v, Ew, Gw) in enumerate(wkb):
            Ep, Gp, res = ph[par[iw]] if iw in par else (np.nan, np.nan, False)
            out.append((J, v, Ew, Gw, Ep, Gp, res, Vt, Gp if res else Gw))
        J += 1
    w = {}
    for T in (30.0, 90.0, 200.0):
        qb = CX.partition(lv, T)[0][0]
        Eq = lambda x: x[4] if x[6] else x[2]
        fa = sum((2 * x[0] + 1) * np.exp(-C2 * Eq(x) / T) for x in out) / qb
        f1 = sum((2 * x[0] + 1) * np.exp(-C2 * Eq(x) / T) for x in out if HBAR_CM_PS / x[8] > 1000.0) / qb
        w["%.0f" % T] = dict(f_all=float(fa), f_1ns=float(f1), dG_all=float(-RG * T * np.log(1 + fa)),
                             dG_1ns=float(-RG * T * np.log(1 + f1)))
    return len(out), w


def quantum_B(V, g, lv, T):
    m_ = mu(g)
    K = rovib.kinetic_factor(m_)
    kmax = np.sqrt(25.0 / (VI.beta_cm(T) * K))
    ks = np.linspace(1e-3, kmax, 500)
    Rb = 16.0
    ls = np.arange(0, int(kmax * Rb) + 1)
    # inner start of the phase-shift integration: 2.4 A; 2.0 A for He, whose v00 (Gubbels et al.) is only
    # 1164 cm-1 at 2.4 A (Bq at 296.15 K converged at 2.0 A; Ne unchanged between 2.4 and 2.0 A)
    d = scattering.phase_shifts(V, m_, ls, ks, 2.0 if g == "He" else 2.4, Rb, 0.004)
    Bq, Bb, Bc = VI.B_quantum(lv, d, ls, ks, T, m_)
    Bq += -2 * np.pi * NA * VI._tail_mayer(VI.beta_cm(T), V.C6, Rb) * 1e-24
    return float(Bq), [float(d[l, 0] / np.pi) for l in range(min(4, len(ls)))]


def analyze(V, g, tag, quantum=True, qb=True):
    t0 = time.time()
    m_ = mu(g)
    Rm, Vm = V.minimum(2.8, 6.0)
    lv = rovib.all_levels(V, m_, *GRID)
    out = dict(De_cm=float(-Vm), De_meV=float(-Vm / CM), Rm=float(Rm), C6t=float(V.C6),
               nv=len(lv[0]), Jmax=max(lv), N=int(sum(len(e) for e in lv.values())),
               g=int(sum((2 * J + 1) * len(e) for J, e in lv.items())),
               E0=[float(x) for x in lv[0]], E01=float(lv[1][0] - lv[0][0]) if 1 in lv else None,
               const=dunham(lv))
    e0 = np.array(lv[0])
    if len(e0) >= 3:
        v = np.arange(len(e0))[-3:]
        a, b = np.polyfit(v, (-e0[-3:]) ** (1 / 3), 1)
        out["LRB_vD"] = float(-b / a)
    A = CX.association(lv, np.array(TG), m_)
    out["thermo"] = {k: [float(x) for x in A[k]] for k in ("T", "q", "K", "Kc", "dG0", "dH0", "dS0")}
    f = lambda T: float(CX.association(lv, np.array([T]), m_)["dG0"][0])
    out["Tstar"] = float(brentq(f, 1.0, 200.0)) if f(1.0) < 0 < f(200.0) else None
    K90 = A["K"][TG.index(90.0)]
    out["xc_90_1bar"] = float(K90 / (1 + K90))
    out["P_v0_90"] = float(CX.populations(lv, 90.0, by="v").get(0, 0.0))
    b0 = np.exp(-C2 * e0 / 90.0)
    out["P_v0_J0only_90"] = float(b0[0] / b0.sum())
    lv1 = {J: e for J, e in lv.items() if J <= 1}
    out["trunc_J1"] = {"%.0f" % T: float(RG * T * np.log(CX.partition(lv, T)[0][0] / CX.partition(lv1, T)[0][0]))
                       for T in (90.0, 200.0)}
    if out["const"] and g in ("Ar", "Kr"):
        out["closed"] = {"%.0f" % T: closed_forms(lv, out["const"], T) for T in (30.0, 90.0, 200.0)}
    out["B"] = {}
    for T in TB:
        bc = float(VI.B_classical(V, T, C6=V.C6, Rt=40.0, lo=0.8, hi=40.0))
        b1 = float(VI.B_wk(V, T, m_, 1, Rt=40.0, lo=0.8, hi=40.0))
        b2 = float(VI.B_wk(V, T, m_, 2, Rt=40.0, lo=0.8, hi=40.0))
        bb = float(-NA / 2 * CX.association(lv, np.array([T]), m_)["Kc"][0] * 1e-24)
        out["B"]["%.2f" % T] = dict(Bcl=bc, WK1=b1, WK2=b2, Bb=bb)
    fb = lambda T: float(VI.B_classical(V, T, C6=V.C6, Rt=40.0, lo=0.8, hi=40.0))
    out["T_Boyle"] = float(brentq(fb, 30.0, 2000.0)) if fb(30.0) < 0 < fb(2000.0) else None
    if quantum:
        out["Bq"] = {}
        for T in TQ[g]:
            bq, lev = quantum_B(V, g, lv, T)
            out["Bq"]["%.2f" % T] = dict(Bq=bq, levinson=lev, nbound=[len(lv.get(l, [])) for l in range(4)])
    if qb:
        out["quasibound_n"], out["quasibound"] = quasibound(V, g, lv)
    lvi = rovib.all_levels(V, mu(g, True), *GRID)
    out["iso"] = dict(B0_MHz=float((lvi[1][0] - lvi[0][0]) / 2 * MHZ) if 1 in lvi else None,
                      nu_s=float(lvi[0][1] - lvi[0][0]) if len(lvi[0]) > 1 else None, D0=float(-lvi[0][0]))
    print("%s: De %.2f cm-1 (%.3f meV) at %.3f A; nv %d, N %d, Jmax %d, E00 %.3f; dG90 %.3f; T* %s; B(296.15) %.2f"
          " (WK1 %.3f); B0(iso) %s MHz, nu_s %s, D0 %.2f (%.0f s)"
          % (tag, out["De_cm"], out["De_meV"], out["Rm"], out["nv"], out["N"], out["Jmax"], out["E0"][0],
             out["thermo"]["dG0"][2], "%.1f" % out["Tstar"] if out["Tstar"] else "-", out["B"]["296.15"]["Bcl"],
             out["B"]["296.15"]["WK1"], "%.1f" % out["iso"]["B0_MHz"] if out["iso"]["B0_MHz"] else "-",
             "%.2f" % out["iso"]["nu_s"] if out["iso"]["nu_s"] else "-", out["iso"]["D0"], time.time() - t0), flush=True)
    return out


def gubbels_v00(frame="cm"):
    """NH3-He: isotropic term of the CCSD(T) surface of Gubbels et al. (2012) at rho0 (p5_gubbels.py).
    frame "cm": about the c.m. (the frame of the routine), 2.12-40.2 A; "N", "V0_3site", "mean3": about N,
    2.19-15 A. Tail beyond the last point: the C6 of the isotropic term of the fit (30-76 a0)."""
    G = json.load(open(os.path.join(ANALYSIS, "data_p3", "p5_gubbels.json")))
    c6 = G["v00"]["rho0"]["C6"] * EHA6
    if frame == "cm":
        R, v = G["grid_v00_rho0"]["R"], G["grid_v00_rho0"]["V"]
    else:
        key = {"N": "v00", "V0_3site": "V0_3site", "mean3": "mean3"}[frame]
        R, v = G["N_curves"]["R"], G["N_curves"][key]
    return P.Spline(np.array(R), np.array(v), c6=c6)


REF = sys.argv[1]
ONLY = sys.argv[2:]
Z = zipfile.ZipFile(os.path.join(REF, "184303_1_supplements.zip"))
src_ = {"Ar": os.path.join(REF, "abinitio.txt"), "Ne": io.StringIO(Z.read("abinitio_nh3ne.txt").decode()),
        "Kr": io.StringIO(Z.read("abinitio_nh3kr.txt").decode())}
OUTF = os.path.join(ANALYSIS, "data_p3", "p4_reference.json")
RES = json.load(open(OUTF)) if ONLY and os.path.exists(OUTF) else {}
for g in ("Ar", "Ne", "Kr"):
    if ONLY and not {"%s|cm" % g, "%s|N" % g} & set(ONLY):
        continue
    S = Surface(src_[g])
    Rc, vc = v00_cm(S)
    Vc = P.Spline(Rc, vc, c6=C6_PUB[g] * EHA6)
    RES["%s|cm" % g] = analyze(Vc, g, "%s v00 c.m." % g)
    RES["%s|cm" % g]["grid"] = dict(R=[float(x) for x in Rc[::5]], V=[float(x) for x in vc[::5]])
    json.dump(RES, open(OUTF, "w"), indent=1)
    VN = P.Spline(S.R, S.v00_nodes(), c6=C6_PUB[g] * EHA6)
    RES["%s|N" % g] = analyze(VN, g, "%s v00 N   " % g, quantum=False, qb=False)
    json.dump(RES, open(OUTF, "w"), indent=1)
# He: v00 of the CCSD(T) surface of Gubbels et al. (2012)
if not ONLY or "He|cm" in ONLY:
    Vh = gubbels_v00("cm")
    RES["He|cm"] = analyze(Vh, "He", "He v00 c.m. (Gubbels)")
    RES["He|cm"]["grid"] = dict(R=[float(x) for x in Vh.sp.x[::5]], V=[float(x) for x in Vh.sp(Vh.sp.x[::5])])
    json.dump(RES, open(OUTF, "w"), indent=1)
for fr in ("N", "V0_3site", "mean3"):
    if not ONLY or "He|" + fr in ONLY:
        RES["He|" + fr] = analyze(gubbels_v00(fr), "He", "He %s (Gubbels)" % fr, quantum=False, qb=False)
        json.dump(RES, open(OUTF, "w"), indent=1)
# He: SAPT2+/aug-cc-pV5Z, Legendre V0 (N frame), workflow construction (comparison)
WF = os.path.join(ROOT, "Workflow_NH3Ng", "data", "He")


def rd(name):
    with open(os.path.join(WF, name)) as fh:
        rows = list(csv.DictReader(fh))
    return np.array([float(r["R_angstrom"]) for r in rows]), np.array([float(r["E_meV"]) for r in rows]) * CM


def sw(R, E):
    try:
        s_ = P.Spline(R, E)
        if s_.V0 >= 100.0:
            return s_
    except ValueError:
        pass
    return P.Spline(R, E, wall=P.fit_ilj(R, E)[0])


mean = sw(*rd("sapt2+_aug-cc-pv5z_mean.csv"))
sites = [sw(*rd("sapt2+_aug-cc-pv5z_s%d.csv" % s)) for s in (1, 2, 3)]
leg = P.LegendreSites(sites, [-1.0, 1.0, 0.37688], Rlow=max(s_.R0 for s_ in sites), wall=mean)
V0 = leg.component(0)
V0.C6 = float(np.linalg.inv(np.polynomial.legendre.legvander(np.array([-1.0, 1.0, 0.37688]), 2))[0]
              @ np.array([s_.C6 for s_ in sites]))
RES["He|V0"] = analyze(V0, "He", "He V0 (SAPT2+/a5Z)") if not ONLY or "He|V0" in ONLY else RES["He|V0"]
json.dump(RES, open(OUTF, "w"), indent=1)
print("done")
