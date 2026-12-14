#!/usr/bin/env python3
"""si_p4_data.py -- SI material of option (d) (report 06, Major 7).

Writes SI_data/NH3Ng_isotropic_potentials.csv (reference isotropic potentials on a radial grid:
v00 of the CCSD(T) surfaces in the center-of-mass frame: Gubbels et al. 2012 for He, Loreau et al.
for Ne, Ar, Kr) and sections/si_components.tex (tail coefficients of the reference
potentials and SAPT components at the minimum of each site of the curves analyzed in the text).
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.dirname(HERE)
for _d in ("SI_data", "sections"):
    os.makedirs(os.path.join(ANALYSIS, _d), exist_ok=True)
ROOT = os.path.dirname(os.path.dirname(ANALYSIS))
sys.path.insert(0, os.environ.get("DVRKING", os.path.join(ROOT, "DVRKing")))  # clone of github.com/rafaelfv27/DVRKing
import potentials as P   # noqa: E402
CM = 8.0655439
HC, BOHR = 219474.6313632, 0.529177210903
EHA6 = HC * BOHR**6
C6_PUB = {"Ne": 24.97, "Ar": 79.86, "Kr": 113.6,
          "He": json.load(open(os.path.join(ANALYSIS, "data_p3", "p5_gubbels.json")))["v00"]["rho0"]["C6"]}
LV = json.load(open(os.path.join(ANALYSIS, "data_p3", "p4_levels.json")))
WF = os.path.join(ROOT, "Workflow_NH3Ng", "data")
rows, tails = [], {}
for g in ("He", "Ne", "Ar", "Kr"):
    R, V = np.array(LV["grid"][g]["R"]), np.array(LV["grid"][g]["V"])
    sp = P.Spline(R, V, c6=C6_PUB[g] * EHA6)
    tails[g] = (sp.C6 / EHA6, sp.C8 / (HC * BOHR**8), R[-1])
    rows += [(g, "v00_CCSD(T)_cm", "%.4f" % r, "%.6f" % v) for r, v in zip(R, V)]

out = os.path.join(ANALYSIS, "SI_data", "NH3Ng_isotropic_potentials.csv")
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["gas", "potential", "R_angstrom", "V_cm-1"])
    w.writerows(rows)
print("wrote %s (%d rows)" % (out, len(rows)))
# SAPT components at the minimum of each site (grid minimum) for the curves analyzed in the text
LEV = {"He": ("sapt2+", "aug-cc-pv5z"), "Ne": ("sapt2+", "aug-cc-pv5z"), "Ar": ("sapt0", "aug-cc-pvqz"),
       "Kr": ("sapt0", "aug-cc-pvqz")}
comp = []
for g, (m, b) in LEV.items():
    for s in (1, 2, 3):
        with open(os.path.join(WF, g, "%s_%s_s%d.csv" % (m, b, s))) as f:
            d = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]
        r = min(d, key=lambda x: x["E_meV"])
        comp.append((g, s, r["R_angstrom"], r["E_meV"], r["elst_meV"], r["exch_meV"], r["ind_meV"], r["disp_meV"]))
tex = [r"""\begin{table}[htb]
  \caption{SAPT Components (meV) at the Minimum of Each Site Curve and Tail
  Coefficients of the Reference Isotropic Potentials\textsuperscript{\emph{a}}}
  \label{tbl:components}
  \centering\small
  \begin{tabular}{llcccccc}
    \toprule
    Ng & site & $R$ (\AA) & $E_\mathrm{int}$ & elst & exch & ind & disp \\
    \midrule"""]
for g, s, R, E, el, ex, ind, di in comp:
    tex.append("    %s & %d & %.2f & $%.3f$ & $%.3f$ & $%.3f$ & $%.3f$ & $%.3f$ \\\\" % (g if s == 1 else "", s, R, E, el, ex, ind, di))
tex.append(r"""    \bottomrule
  \end{tabular}

  \raggedright
  \textsuperscript{\emph{a}} SAPT2+/aug-cc-pV5Z (He, Ne) and SAPT0/aug-cc-pVQZ (Ar, Kr),
  minimum on the ab initio grid; the totals include $\delta$HF. Tail of the reference
  potentials beyond the last point: """ + "; ".join(
    "%s, $C_6 = %.2f$ and $C_8^t = %.0f$~$E_h a_0^8$ (from %.1f~\\AA)" % (g, t[0], t[1], t[2]) for g, t in tails.items() if t[1] is not None)
    + "." + """
\\end{table}""")
open(os.path.join(ANALYSIS, "sections", "si_components.tex"), "w", encoding="utf-8").write("\n".join(tex) + "\n")
print("wrote sections/si_components.tex")
for c in comp:
    print(c)
print(tails)
