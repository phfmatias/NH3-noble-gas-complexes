#!/usr/bin/env python3
"""p4_levels.py -- reference potentials of option (d): full grids, all bound levels, and the
derived quantities used in the text and figures (He: v00 of the Gubbels et al. surface, p5_gubbels.py) (DeltaG(T) grids, T* with c0 = 1 mol/L, Dunham
diagnostics, rigid-rotor estimate of the infinite rotor sum above dissociation, closed-form ratios on
a T grid for NH3-Ar).
Output: paper/analysis/data_p3/p4_levels.json.  Usage (from paper/analysis): python scripts/p4_levels.py <REF folder>
"""
import io
import json
import os
import sys
import zipfile

import numpy as np
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.dirname(HERE)
src = open(os.path.join(HERE, "p4_reference.py"), encoding="utf-8").read()
defs = src.split("REF = sys.argv[1]")[0]
ns = {"__file__": os.path.join(HERE, "p4_reference.py")}
exec(compile(defs, "p4_reference_defs", "exec"), ns)
P, rovib, CX, Surface, v00_cm, mu = ns["P"], ns["rovib"], ns["CX"], ns["Surface"], ns["v00_cm"], ns["mu"]
C6_PUB, EHA6, dunham, closed_forms = ns["C6_PUB"], ns["EHA6"], ns["dunham"], ns["closed_forms"]
C2, RG, KB = 1.438776877, 8.314462618e-3, 1.380649e-23
REF = sys.argv[1]
Z = zipfile.ZipFile(os.path.join(REF, "184303_1_supplements.zip"))
srcs = {"Ar": os.path.join(REF, "abinitio.txt"), "Ne": io.StringIO(Z.read("abinitio_nh3ne.txt").decode()),
        "Kr": io.StringIO(Z.read("abinitio_nh3kr.txt").decode())}
OUT = {}
TT = np.arange(10.0, 300.01, 2.0)
pots = {}
for g in ("Ne", "Ar", "Kr"):
    S = Surface(srcs[g])
    R, v = v00_cm(S)
    pots[g] = P.Spline(R, v, c6=C6_PUB[g] * EHA6)
    OUT.setdefault("grid", {})[g] = dict(R=[float(x) for x in R], V=[float(x) for x in v])
pots["He"] = ns["gubbels_v00"]("cm")          # v00 of the Gubbels et al. (2012) surface
GH = json.load(open(os.path.join(ANALYSIS, "data_p3", "p5_gubbels.json")))["grid_v00_rho0"]
OUT["grid"]["He"] = dict(R=GH["R"], V=GH["V"])
for g, V in pots.items():
    m_ = mu(g)
    lv = rovib.all_levels(V, m_, 2.2, 60.0, 1610)
    A = CX.association(lv, TT, m_)
    o = dict(levels={str(J): [float(x) for x in e] for J, e in lv.items()},
             T=[float(x) for x in TT], dG0=[float(x) for x in A["dG0"]], Kc=[float(x) for x in A["Kc"]])
    lv1 = {J: e for J, e in lv.items() if J <= 1}
    o["dG0_J1"] = [float(x) for x in CX.association(lv1, TT, m_)["dG0"]]
    # T* with c0 = 1 mol/L: K_c c0 = 1 (Kc in A^3 per pair)
    fc = lambda T: float(CX.association(lv, np.array([T]), m_)["Kc"][0]) * 1e-27 * 6.02214076e23 * 1.0 - 1.0
    o["Tstar_c0"] = float(brentq(fc, 2.0, 400.0)) if fc(2.0) > 0 > fc(400.0) else None
    c = dunham(lv)
    if c:
        u = np.arange(len(lv[0])) + 0.5
        G = c["we"] * u - c["wexe"] * u**2 + c["weye"] * u**3
        Gd = G - G[0]
        Ed = np.array(lv[0]) - lv[0][0]
        o["dunham_miss"] = [float(x) for x in (Gd - Ed)]
        vv = np.linspace(0, 20, 20001)
        Gc = c["we"] * (vv + .5) - c["wexe"] * (vv + .5)**2 + c["weye"] * (vv + .5)**3
        i = int(np.argmax(Gc))
        o["dunham_max"] = dict(v=float(vv[i]), E=float(Gc[i] - G[0] + lv[0][0]))
        Rm, Vm = V.minimum(2.8, 6.0)
        o["omega_harm"] = float(np.sqrt(2 * rovib.kinetic_factor(m_) * V.d2(np.array([Rm]))[0]))
        o["first_quantum"] = float(lv[0][1] - lv[0][0])
        o["we_over_harm"] = float(c["we"] / o["omega_harm"])
        Bv = c["Be"] - c["ae"] * 0.5
        J = np.arange(0, 400)
        w = (2 * J + 1) * np.exp(-C2 * Bv * J * (J + 1) / 100.0)
        jmax0 = max(Jj for Jj, e in lv.items() if len(e) > 0)
        o["rr_frac_above_100K"] = float(w[J > jmax0].sum() / w.sum())
    if g == "Ar" and c:
        Tc = np.arange(10.0, 300.01, 2.0)
        o["closed_T"] = [float(x) for x in Tc]
        o["closed"] = [closed_forms(lv, c, T) for T in Tc]
    OUT[g] = o
    print(g, "N %d; T*(c0) %s; dunham max %s; harm %s; first %s; we/harm %s; rr frac %s"
          % (sum(len(e) for e in lv.values()), o["Tstar_c0"], o.get("dunham_max"), o.get("omega_harm"),
             o.get("first_quantum"), o.get("we_over_harm"), o.get("rr_frac_above_100K")), flush=True)
    if "dunham_miss" in o:
        print("   Dunham - DVR (J=0):", " ".join("%.3f" % x for x in o["dunham_miss"]), flush=True)
json.dump(OUT, open(os.path.join(ANALYSIS, "data_p3", "p4_levels.json"), "w"))
print("done")
