#!/usr/bin/env python3
"""compare_potentials.py -- spline reference versus analytical fits (ILJ, Ryd6, LJ).

Reads the workflow data (Workflow_NH3Ng/data/*.json, read only) and writes
  sections/tbl_compare.tex   table: De, rms, number of levels, E(0,0), we, wexe,
                             dG0(90 K), B12(296 K) for the spline, ILJ, and Ryd6
  figures/fig_fits.pdf       residuals of the fits against the ab initio points
                             and the long-range behavior beyond the last point
Usage (from paper/analysis):  python scripts/compare_potentials.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.dirname(HERE)
for _d in ("sections", "figures"):
    os.makedirs(os.path.join(ANALYSIS, _d), exist_ok=True)
DATA = os.path.join(os.path.dirname(os.path.dirname(ANALYSIS)), "Workflow_NH3Ng", "data")
H, KB, AMU, EV, C_CM = 6.62607015e-34, 1.380649e-23, 1.66053906660e-27, 1.602176634e-19, 2.99792458e10
C2 = H * C_CM / KB
MEV_CM = 1e-3 * EV / (H * C_CM)
RGAS = 8.314462618
M = {"He": 4.002602, "Ne": 20.1797, "Ar": 39.948, "Kr": 83.798}
mu = lambda g: M[g] * 17.0305 / (M[g] + 17.0305)
GASES = ("He", "Ne", "Ar", "Kr")
AJ = json.load(open(os.path.join(DATA, "fits.json")))["gases"]
NV = json.load(open(os.path.join(DATA, "levels.json")))
VIR = json.load(open(os.path.join(DATA, "virial.json")))
T296 = VIR["T"].index(296.15)


def dG0(lv, T, g):
    pref = (H / np.sqrt(2 * np.pi * AMU * KB))**3 * 1e5 / KB
    q = sum((2 * J + 1) * np.exp(-C2 * e / T).sum() for J, e in lv.items())
    return -RGAS * T * np.log(pref * q / (mu(g)**1.5 * T**2.5)) / 1000


def constants(lv):
    if len(lv.get(0, [])) < 4 or len(lv.get(1, [])) < 3:
        return None, None
    d = [lv[0][v] - lv[0][0] for v in (1, 2, 3)]
    we = (141 * d[0] - 93 * d[1] + 23 * d[2]) / 24
    wexe = (13 * d[0] - 11 * d[1] + 3 * d[2]) / 4
    return we, wexe


rows, out = [], {}
for g in GASES:
    a = AJ[g]
    for pot, lab in (("spline", "spline"), ("ILJ", "ILJ"), ("Ryd6", "Ryd6")):
        lv = {int(J): np.array(e) for J, e in NV["levels"][g][pot].items()}
        De = a["spline_min"][1] if pot == "spline" else a[pot][0]
        rms = None if pot == "spline" else a["rms"][pot]
        we, wexe = constants(lv)
        r = dict(De=De, rms=rms, nv=len(lv[0]), E00=lv[0][0], we=we, wexe=wexe,
                 dG=dG0(lv, 90.0, g), B=VIR["B"][g][pot][T296])
        out[(g, pot)] = r
        print("%s %-6s De=%.4f rms=%s nv=%d E00=%.3f we=%s wexe=%s dG90=%.3f B296=%.2f"
              % (g, pot, De, "-" if rms is None else "%.1e" % rms, r["nv"], r["E00"],
                 "-" if we is None else "%.2f" % we, "-" if wexe is None else "%.3f" % wexe, r["dG"], r["B"]))
        f = lambda v, fmt: "---" if v is None else fmt % v
        rms_s = "---" if rms is None else r"$%s$" % (("%.1e" % rms).replace("e-0", r"\times10^{-") + "}")
        rows.append("%s & %s & %.3f & %d & $%.2f$ & %s & %s & %.3f & $%.1f$ \\\\" % (
            g if pot == "spline" else "", lab, De, r["nv"], r["E00"],
            f(we, "%.2f"), f(wexe, "%.3f"), r["dG"], r["B"]))
    if g != "Kr":
        rows.append(r"\addlinespace")

tex = r"""\begin{table}[htb]
  \caption{Properties of \ce{NH3}--Ng Obtained with the Spline Reference Potential
  and with the ILJ and Ryd6 Fits to the Same Three-Site Mean
  Curves\textsuperscript{\emph{a}}}
  \label{tbl:compare}
  \centering\small
  \resizebox{\linewidth}{!}{%
  \begin{tabular}{llccccccc}
    \toprule
    & potential & $\De$ (meV) & $n_v$ & $E(0,0)$ (\wn) & $\omega_e$ (\wn) &
      $\omega_e x_e$ (\wn) & $\Delta G^\circ(90~\mathrm{K})$ (\kJmol) & $\Bcl(296~\mathrm{K})$ (\cmmol) \\
    \midrule
""" + "\n".join("    " + r for r in rows) + r"""
    \bottomrule
  \end{tabular}}

  \raggedright
  \textsuperscript{\emph{a}} rms deviations of the fits in Table~\ref{tbl:fits}; $n_v$: number of vibrational levels for $J = 0$; $\omega_e$ and
  $\omega_e x_e$ from eq~\ref{eq:constants} (at least four levels needed);
  $\Delta G^\circ$ at $p^\circ = 1$~bar from the direct sum over the bound
  states of each potential.
\end{table}
"""
open(os.path.join(ANALYSIS, "sections", "tbl_compare.tex"), "w", encoding="utf-8").write(tex)
for g in ("Ar", "Kr"):
    print("%s: E00(ILJ)-E00(spline) = %+.3f cm-1 ; E00(Ryd6)-E00(spline) = %+.3f ; we ILJ/spline = %.3f"
          % (g, out[(g, "ILJ")]["E00"] - out[(g, "spline")]["E00"], out[(g, "Ryd6")]["E00"] - out[(g, "spline")]["E00"],
             out[(g, "ILJ")]["we"] / out[(g, "spline")]["we"]))

# ---------------------------------------------------------------- figure
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, GRAY, GRID = "#1f1f1e", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.grid": True, "grid.color": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "legend.fontsize": 7, "savefig.bbox": "tight", "axes.edgecolor": "#b9b8b3"})


def ilj(R, eps, Rm, beta):
    x = R / Rm
    n = beta + 4 * x**2
    return eps * (6 / (n - 6) * x**(-n) - n / (n - 6) * x**(-6))


def ryd6(R, De, Re, *c):
    rho = R - Re
    return -De * (1 + sum(ci * rho**(i + 1) for i, ci in enumerate(c))) * np.exp(-c[0] * rho)


def lj(R, eps, sig):
    return 4 * eps * ((sig / R)**12 - (sig / R)**6)


fig, axs = plt.subplots(2, 2, figsize=(6.6, 4.8))
for k, g in enumerate(("Ar", "Kr")):
    a = AJ[g]
    R, E = np.array(a["R"]), np.array(a["E"])
    ax = axs[0, k]
    for f, p, lab, col in ((ilj, a["ILJ"], "ILJ", CAT[0]), (ryd6, a["Ryd6"], "Ryd6", CAT[2]), (lj, a["LJ"], "LJ", CAT[1])):
        ax.plot(R, f(R, *p) - E, "o-", ms=2.5, lw=1.0, color=col, label=lab)
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xlim(3.2, 8.0)
    ax.set_ylim(-0.8, 0.8)
    ax.set_title("(%s) NH$_3$–%s: fit $-$ ab initio" % ("ab"[k], g), loc="left", fontsize=8.5)
    ax.set_xlabel("R (Å)")
    ax.set_ylabel("residual (meV)")
    if k == 0:
        ax.legend(loc="lower right")
    ax = axs[1, k]
    Rl = np.linspace(6.5, 15.0, 200)
    # physical asymptote: C6 = C6,disp + C6,ind from the SAPT component tails (C6 table)
    C6 = a["C6_meVA6"]
    ax.plot(Rl, -C6 / Rl**6, color=INK, lw=1.6, label="$-C_6/R^6$ (SAPT tails)")
    for f, p, lab, col in ((ilj, a["ILJ"], "ILJ", CAT[0]), (ryd6, a["Ryd6"], "Ryd6", CAT[2])):
        ax.plot(Rl, f(Rl, *p), "--", lw=1.3, color=col, label=lab)
    ax.plot(R[R > 6.5], E[R > 6.5], "o", color=GRAY, ms=3, label="ab initio")
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_xlim(6.5, 15.0)
    ax.set_title("(%s) NH$_3$–%s: long range" % ("cd"[k], g), loc="left", fontsize=8.5)
    ax.set_xlabel("R (Å)")
    ax.set_ylabel("V (meV)")
    if k == 0:
        ax.legend(loc="lower right", fontsize=6.3)
    print("%s: SAPT C6 = %.0f meV A^6" % (g, C6))
fig.tight_layout()
fig.savefig(os.path.join(ANALYSIS, "figures", "fig_fits.pdf"))
print("wrote sections/tbl_compare.tex and figures/fig_fits.pdf")
