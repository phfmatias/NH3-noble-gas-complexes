#!/usr/bin/env python3
"""p4_curves.py -- temperature curves for the figures (option d of 2026-12-10).

NH3-Ar: classical B12 of v00 (c.m. frame) with WK1, and classical B12 of the full anisotropic CCSD(T)
surface (rigid NH3), 200-400 K. NH3-He (v00 of the CCSD(T) surface of Gubbels et al. 2012): classical, WK1, WK2 and
exact quantum (Beth-Uhlenbeck) B12 on a dense grid, 30-300 K (report 06, Minor 10).
Output: paper/analysis/data_p3/p4_curves.json.  Usage (from paper/analysis): python scripts/p4_curves.py <REF folder>
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.dirname(HERE)
src = open(os.path.join(HERE, "p4_reference.py"), encoding="utf-8").read().split("REF = sys.argv[1]")[0]
ns = {"__file__": os.path.join(HERE, "p4_reference.py")}
exec(compile(src, "p4_reference_defs", "exec"), ns)
P, VI, rovib, Surface = ns["P"], ns["VI"], ns["rovib"], ns["Surface"]
C6_PUB, EHA6, mu, quantum_B, v00_cm = ns["C6_PUB"], ns["EHA6"], ns["mu"], ns["quantum_B"], ns["v00_cm"]
B_aniso = ns["ns"]["B_aniso"]
t0 = time.time()
REF = sys.argv[1]
OUT = {}
S = Surface(os.path.join(REF, "abinitio.txt"))
Rc, vc = v00_cm(S)
V = P.Spline(Rc, vc, c6=C6_PUB["Ar"] * EHA6)
TA = [200.0, 220.0, 238.15, 253.15, 273.15, 296.15, 320.0, 350.0, 400.0]
OUT["Ar"] = dict(T=TA, Bcl=[float(VI.B_classical(V, T, C6=V.C6, Rt=40.0, lo=0.8, hi=40.0)) for T in TA],
                 WK1=[float(VI.B_wk(V, T, mu("Ar"), 1, Rt=40.0, lo=0.8, hi=40.0)) for T in TA],
                 Baniso=[B_aniso(S, T, V.C6) for T in TA])
print("Ar done (%.0f s)" % (time.time() - t0), flush=True)
# He: v00 of the CCSD(T) surface of Gubbels et al. (2012), c.m. frame (p5_gubbels.py)
V0 = ns["gubbels_v00"]("cm")
lv = rovib.all_levels(V0, mu("He"), 2.2, 60.0, 1610)
TH = [30.0, 40.0, 50.0, 60.0, 75.0, 100.0, 125.0, 150.0, 200.0, 250.0, 296.15]
OUT["He"] = dict(T=TH, Bcl=[], WK1=[], WK2=[], Bq=[])
for T in TH:
    OUT["He"]["Bcl"].append(float(VI.B_classical(V0, T, C6=V0.C6, Rt=40.0, lo=0.8, hi=40.0)))
    OUT["He"]["WK1"].append(float(VI.B_wk(V0, T, mu("He"), 1, Rt=40.0, lo=0.8, hi=40.0)))
    OUT["He"]["WK2"].append(float(VI.B_wk(V0, T, mu("He"), 2, Rt=40.0, lo=0.8, hi=40.0)))
    OUT["He"]["Bq"].append(quantum_B(V0, "He", lv, T)[0])
    print("He %.2f K: Bcl %.2f WK1 %.3f WK2 %.4f Bq %.2f (%.0f s)" % (T, OUT["He"]["Bcl"][-1], OUT["He"]["WK1"][-1],
          OUT["He"]["WK2"][-1], OUT["He"]["Bq"][-1], time.time() - t0), flush=True)
json.dump(OUT, open(os.path.join(ANALYSIS, "data_p3", "p4_curves.json"), "w"), indent=1)
print("done")
