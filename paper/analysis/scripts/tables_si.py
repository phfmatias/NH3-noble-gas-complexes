#!/usr/bin/env python3
"""tables_si.py -- builds the long SI tables from the workflow data (read only).

  si_wells.tex      well depth of the three-site mean, all methods and basis sets
                    (Workflow_NH3Ng/output/10_curation.txt, section 6)
  si_hierarchy.tex  observables of every curve of the hierarchy
                    (Workflow_NH3Ng/data/hierarchy.json)

Usage (from paper/analysis):  python scripts/tables_si.py
"""
import json
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.dirname(HERE)
WF = os.path.join(os.path.dirname(os.path.dirname(ANALYSIS)), "Workflow_NH3Ng")
OUT = os.path.join(ANALYSIS, "sections")
os.makedirs(OUT, exist_ok=True)

METH = {"sapt0": "SAPT0", "sapt2": "SAPT2", "sapt2+": "SAPT2+", "sapt2+(3)": "SAPT2+(3)",
        "sapt2+3": "SAPT2+3", "mp2": "MP2", "mp4": "MP4", "ccsd": "CCSD", "ccsd(t)": "CCSD(T)"}
BAS = {"jun-cc-pvdz": "jDZ", "aug-cc-pvdz": "aDZ", "jun-cc-pvtz": "jTZ", "aug-cc-pvtz": "aTZ",
       "aug-cc-pvqz": "aQZ", "aug-cc-pv5z": "a5Z"}

# ---------------------------------------------------------------- wells
lines = open(os.path.join(WF, "output", "10_curation.txt"), encoding="utf-8", errors="replace").read().splitlines()
i0 = next(i for i, l in enumerate(lines) if l.startswith("--- 6."))
rows, gas = [], None
for l in lines[i0 + 2:]:
    if l.startswith("---") or l.strip().startswith("(i)"):
        break
    s = l.split()
    if len(s) == 1:
        gas = s[0]
        rows.append(r"\midrule" + "\n" + r"\multicolumn{7}{l}{\ce{NH3}--%s} \\" % gas)
    elif len(s) == 7:
        vals = [("---" if v == "-" else v) for v in s[1:]]
        rows.append("%s & %s \\\\" % (METH[s[0]], " & ".join(vals)))
tex = r"""\begin{table}[htb]
  \caption{Well Depth $D_e$ (meV) of the Three-Site Mean Curve for Every Method
  and Basis Set\textsuperscript{\emph{a}}}
  \label{tbl:SIwells}
  \centering\small
  \begin{tabular}{lcccccc}
    \toprule
    method & jun-cc-pVDZ & aug-cc-pVDZ & jun-cc-pVTZ & aug-cc-pVTZ & aug-cc-pVQZ & aug-cc-pV5Z \\
""" + "\n".join("    " + r for r in rows) + r"""
    \bottomrule
  \end{tabular}

  \raggedright
  \textsuperscript{\emph{a}} Lowest value of the mean curve on the ab initio
  grid (not interpolated); ---: curve not available for all three sites.
\end{table}
"""
open(os.path.join(OUT, "si_wells.tex"), "w", encoding="utf-8").write(tex)

# ---------------------------------------------------------------- hierarchy
H = json.load(open(os.path.join(ANALYSIS, "data_p3", "p3_hierarchy_v0.json")))   # Legendre V0 of each curve (2026-12-10)


def f(v, fmt):
    return "---" if v is None or (isinstance(v, float) and math.isnan(v)) else fmt % v


def sci(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "---"
    m, e = ("%.2e" % v).split("e")
    return r"$%s\times10^{%d}$" % (m, int(e))


# Curves with special treatment, read from the workflow log (16_hierarchy.txt):
# "ILJ wall" = wall below the first point from the ILJ fit of the same curve;
# "C6<0" = negative C6^t from the continuity conditions (tail kept to 40 A only).
FLAG = {}
gas = None
for l in open(os.path.join(WF, "output", "16_hierarchy.txt"), encoding="utf-8", errors="replace"):
    mg = re.match(r"^--- (He|Ne|Ar|Kr):", l)
    if mg:
        gas = mg.group(1)
        continue
    s = l.split()
    if gas and len(s) > 2 and s[0] in METH and s[1] in BAS:
        fl = ("b" if "ILJ wall" in l else "") + ("c" if "C6<0" in l else "")
        if "ILJ wall" in l:
            FLAG[(gas, s[0], s[1])] = "b"
for g_ in H:                                   # negative C6 of V0 (Legendre combination of the sites)
    for k_, v_ in H[g_].items():
        if v_.get("C6neg"):
            m_, b_ = k_.split("|")
            FLAG[(g_, m_, b_)] = FLAG.get((g_, m_, b_), "") + "c"
nILJ = sum("b" in v for v in FLAG.values())
nC6 = sum("c" in v for v in FLAG.values())
print("flags: ILJ wall %d, negative C6 %d" % (nILJ, nC6))
body = []
for g in ("He", "Ne", "Ar", "Kr"):
    body.append(r"\midrule" + "\n" + r"\multicolumn{9}{l}{\ce{NH3}--%s} \\" % g)
    for k, v in H[g].items():
        if "error" in v:
            continue
        m, b = k.split("|")
        fl = FLAG.get((g, m, b), "")
        bas = BAS[b] + (r"\textsuperscript{\emph{%s}}" % ",".join(fl) if fl else "")
        body.append("%s & %s & %s & %s & %s & %s & %s & %s & %s \\\\" % (
            METH[m], bas, f(v.get("De"), "%.3f"), f(v.get("Rm"), "%.3f"), str(v.get("nv", "---")),
            sci(v.get("K90")), f(v.get("dG90"), "%.3f"), f(v.get("B100"), "%.2f"), f(v.get("B296"), "%.2f")))
tex = r"""{\small
\begin{longtable}{llccccccc}
  \caption{Observables Obtained from the Legendre $V_0$ of Every Curve of the
  Method/Basis Hierarchy\textsuperscript{\emph{a}}}
  \label{tbl:SIhier} \\
  \toprule
  method & basis & $D_e$ (meV) & $R_m$ (\AA) & $n_v$ & $K(90~\mathrm{K})$ &
    $\Delta G^\circ(90~\mathrm{K})$ & $B_{12}(100~\mathrm{K})$ & $B_{12}(296.15~\mathrm{K})$ \\
  \midrule
  \endfirsthead
  \toprule
  method & basis & $D_e$ & $R_m$ & $n_v$ & $K(90~\mathrm{K})$ & $\Delta G^\circ$ & $B_{12}(100)$ & $B_{12}(296.15)$ \\
  \midrule
  \endhead
  \bottomrule
  \multicolumn{9}{p{0.95\linewidth}}{\textsuperscript{\emph{a}} jDZ, jTZ:
  jun-cc-pVDZ, jun-cc-pVTZ; aXZ: aug-cc-pVXZ. $n_v$: number of $J = 0$
  levels; $\Delta G^\circ$ in kJ\,mol$^{-1}$ ($p^\circ = 1$~bar); classical
  $B_{12}$ in cm$^3$\,mol$^{-1}$. Bound states from the lighter DVR grid,
  $[2.4, 45]$~\AA{} with 900 points. ---: not computed (no bound state or no
  tail). \textsuperscript{\emph{b}} Repulsive wall below the first point taken
  from the ILJ fit of the same curve (first point below 100~cm$^{-1}$; """ + str(nILJ) + r"""
  curves); $B_{12}$ at 296.15~K depends on this extrapolation.
  \textsuperscript{\emph{c}} Negative tail coefficient of $V_0$ (Legendre combination of the site $C_6^t$)
  (""" + str(nC6) + r""" curves); the analytical contribution to $B_{12}$ beyond 40~\AA{}
  was set to zero.} \\
  \endlastfoot
""" + "\n".join("  " + r for r in body) + r"""
\end{longtable}
}
"""
open(os.path.join(OUT, "si_hierarchy.tex"), "w", encoding="utf-8").write(tex)
print("wrote sections/si_wells.tex and sections/si_hierarchy.tex")
