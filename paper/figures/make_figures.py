#!/usr/bin/env python3
"""make_figures.py -- figures of the article (Figs. 1-6) and of the SI (Figs. S1-S4). Data: paper/analysis/data_p3/ (p4_levels, p4_curves, p4_reference, p5_quantum_aniso, p3_hierarchy_v0)
and Workflow_NH3Ng/data/fits.json (three-site curves). Nothing is recomputed except the classical B12
of the beam ILJ potential of NH3-Ar (DVRKing), as in figures_p4.py.
Output: paper/figures/Fig1.pdf ... Fig6.pdf, FigS1.pdf ... FigS4.pdf.  Usage: python paper/figures/make_figures.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Arc
from matplotlib.legend_handler import HandlerTuple
import numpy as np
from scipy.interpolate import CubicSpline

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
D3 = os.path.join(ROOT, "paper", "analysis", "data_p3")
OUT = HERE
sys.path.insert(0, os.environ.get("DVRKING", os.path.join(ROOT, "DVRKing")))  # clone of github.com/rafaelfv27/DVRKing
import potentials as P   # noqa: E402
import virial as VI      # noqa: E402

MM = 1 / 25.4
W1, W2 = 84 * MM, 174 * MM
CM = 8.0655439                 # cm-1 per meV
RG = 8.314462618e-3
INK = "#1a1a1a"
GREY = "#7f7f7f"
# Okabe-Ito colours, each gas also with its own marker and line style
COL = {"He": "#0072B2", "Ne": "#E69F00", "Ar": "#009E73", "Kr": "#CC79A7"}
MRK = {"He": "o", "Ne": "s", "Ar": "^", "Kr": "D"}
LS = {"He": "-", "Ne": "--", "Ar": "-.", "Kr": ":"}
GASES = ("He", "Ne", "Ar", "Kr")
plt.rcParams.update({
    "font.family": "Arial", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold", "mathtext.default": "it",
    "axes.linewidth": 0.6, "lines.linewidth": 1.0, "lines.markersize": 4, "axes.edgecolor": INK,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "axes.grid": False, "legend.frameon": False, "legend.handlelength": 2.2,
    "pdf.fonttype": 42, "savefig.dpi": 600, "axes.spines.top": True, "axes.spines.right": True})
GAS = lambda g: "NH$_3$–%s" % g
LV = json.load(open(os.path.join(D3, "p4_levels.json")))
CU = json.load(open(os.path.join(D3, "p4_curves.json")))
QA = json.load(open(os.path.join(D3, "p5_quantum_aniso.json")))
RF = json.load(open(os.path.join(D3, "p4_reference.json")))
AJ = json.load(open(os.path.join(ROOT, "Workflow_NH3Ng", "data", "fits.json")))["gases"]


def label(ax, letter, text=None):
    """panel label above the upper-left corner of the axes, with an optional system name after it"""
    t = ax.annotate("(%s)" % letter, xy=(0, 1), xycoords="axes fraction", xytext=(0, 3),
                    textcoords="offset points", fontsize=9, fontweight="bold", va="bottom", ha="left")
    if text:
        ax.annotate(text, xy=(1, 0), xycoords=t, xytext=(4, 0), textcoords="offset points", fontsize=8,
                    va="bottom", ha="left")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("  figures/" + name)


# ------------------------------------------------------------------ Fig. 1 -- the three approach directions
# NH3 drawn with N at the origin and the C3 axis pointing down to the H3 plane (side view, oblique depth);
# the noble gas approaches along the lone pair (site 1, cos theta = -1), the H3 face (site 2, +1) and an
# N-H bond (site 3, cos theta = 0.37688, theta measured from the C3 axis toward the H atoms).
th3 = np.arccos(0.37688)
rNH = 1.15                      # drawn 1.14 times longer than the real N-H bond, for legibility
fig, ax = plt.subplots(figsize=(W1, 50 * MM))
ax.set_aspect("equal")
ax.axis("off")
ax.plot([-3.3, 4.45], [0, 0], color=GREY, lw=0.6, ls=(0, (4, 3)), zorder=0)
ax.text(4.45, -0.12, "$C_3$", fontsize=8, color=GREY, va="top", ha="right")
Hs = []
for ph in np.radians([0.0, 120.0, 240.0]):
    x = rNH * np.cos(th3)
    y, z = rNH * np.sin(th3) * np.cos(ph), rNH * np.sin(th3) * np.sin(ph)
    Hs.append((x + 0.30 * z, y + 0.22 * z, z))
for xh, yh, z in sorted(Hs, key=lambda h: h[2]):
    front = z > 1e-9 or abs(z) < 1e-9
    ax.plot([0, xh], [0, yh], color="#4d4d4d", lw=2.4, solid_capstyle="round", zorder=2 if z < -1e-9 else 4)
    ax.add_patch(Circle((xh, yh), 0.21, fc="#f4f4f4" if front else "#d9d9d9", ec=INK, lw=0.6,
                        zorder=3 if z < -1e-9 else 6))
ax.add_patch(Circle((0, 0), 0.33, fc="#3c64b4", ec=INK, lw=0.6, zorder=5))
ax.text(0, 0, "N", color="white", fontsize=8, ha="center", va="center", zorder=7, fontweight="bold")
SITES = ((np.array([-1.0, 0.0]), 2.55, "site 1, lone pair", (0.0, 0.52), "center", "bottom"),
         (np.array([1.0, 0.0]), 2.95, "site 2, H$_3$ face", (0.0, 0.52), "center", "bottom"),
         (np.array([np.cos(th3), np.sin(th3)]), 2.85, "site 3, N–H bond", (0.52, 0.0), "left", "center"))
for u, R, name, off, ha, va in SITES:
    p = u * R
    ax.annotate("", xy=(1.42 if u[0] > 0.9 else 0.40) * u, xytext=p - 0.41 * u,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.7, shrinkA=0, shrinkB=0, mutation_scale=7),
                zorder=1)
    ax.add_patch(Circle(p, 0.40, fc="#bcd7ea", ec=INK, lw=0.6, zorder=5))
    ax.text(p[0], p[1], "Ng", fontsize=8, ha="center", va="center", zorder=6)
    ax.text(p[0] + off[0], p[1] + off[1], name, fontsize=8, ha=ha, va=va)
ax.add_patch(Arc((0, 0), 1.5, 1.5, theta1=0, theta2=np.degrees(th3), color=INK, lw=0.6, zorder=1))
am = np.radians(np.degrees(th3) / 2)
ax.text(0.92 * np.cos(am), 0.92 * np.sin(am), r"$\theta$", fontsize=8, ha="left", va="bottom")
ax.set_xlim(-3.35, 4.75)
ax.set_ylim(-1.1, 3.35)
save(fig, "Fig1.pdf")

# ------------------------------------------------------------------ Fig. 2 -- potential energy curves
XS = np.array([-1.0, 1.0, 0.37688])
AMAT = np.vstack([np.ones(3), XS, 0.5 * (3 * XS**2 - 1)]).T
PIR = {"He": (3.70, 2.45), "Ne": (3.67, 5.55), "Ar": (3.83, 13.60), "Kr": (3.94, 17.70)}
fig, axs = plt.subplots(2, 2, figsize=(W2, 126 * MM))
for k, (ax, g) in enumerate(zip(axs.flat, GASES)):
    a = AJ[g]
    Rg = np.linspace(3.2, 7.2, 500)
    sp = [CubicSpline(a["R_s%d" % s], a["E_s%d" % s]) for s in (1, 2, 3)]
    for s, ls in zip((1, 2, 3), ("-", "--", ":")):
        ax.plot(a["R_s%d" % s], a["E_s%d" % s], ls, color="#a6a6a6", lw=0.8, label="site %d" % s)
    V0 = np.linalg.solve(AMAT, np.array([f(Rg) for f in sp]))[0]
    ax.plot(Rg, CubicSpline(a["R"], a["E"])(Rg), color="#D55E00", lw=1.0, ls=(0, (5, 2)), label="three-site mean")
    ax.plot(Rg, V0, color="#0072B2", lw=1.0, ls=(0, (6, 2, 1, 2)), label="three-site $V_0$")
    G = LV["grid"][g]
    ax.plot(np.array(G["R"]), np.array(G["V"]) / CM, color=INK, lw=1.4, label="$v_{00}$, CCSD(T) surface")
    ax.plot([PIR[g][0]], [-PIR[g][1]], marker="x", color=INK, ms=6, mew=1.1, ls="none", label="beam well")
    De = PIR[g][1]
    ax.set_ylim(-1.3 * De, 0.55 * De)
    ax.set_xlim(3.2, 7.2)
    ax.axhline(0, color=GREY, lw=0.5)
    label(ax, "abcd"[k], GAS(g))
    ax.set_xlabel(r"$R$ (Å)")
    ax.set_ylabel(r"$V$ (meV)")
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, handlelength=2.6, columnspacing=1.6,
           bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(pad=0.4, w_pad=1.2, h_pad=0.8, rect=(0, 0.075, 1, 1))
save(fig, "Fig2.pdf")

# ------------------------------------------------------------------ Fig. 3 -- rovibrational ladders
fig, axs = plt.subplots(1, 4, figsize=(W2, 58 * MM))
for k, (ax, g) in enumerate(zip(axs, GASES)):
    lv = {int(J): np.array(e) for J, e in LV[g]["levels"].items()}
    nv = max(len(e) for e in lv.values())
    for v in range(nv):
        Js = [J for J in sorted(lv) if len(lv[J]) > v]
        ax.plot(Js, [lv[J][v] for J in Js], "-", color=COL[g], lw=0.8)
        ax.plot(Js, [lv[J][v] for J in Js], MRK[g], color=COL[g], ms=2.4 if g in ("He", "Ne") else 1.7, mec=COL[g])
    ax.axhline(0, color=GREY, lw=0.5)
    n = sum(len(e) for e in lv.values())
    label(ax, "abcd"[k], GAS(g))
    ax.text(0.95, 0.04, "%d states" % n, transform=ax.transAxes, ha="right", va="bottom", fontsize=8)
    ax.set_xlabel("$J$")
    ax.set_xlim(-0.06 * max(lv), max(lv) * 1.06)
axs[0].set_ylabel(r"$E(v,J)$ ($\mathrm{cm^{-1}}$)")
fig.tight_layout(pad=0.4, w_pad=0.9)
save(fig, "Fig3.pdf")

# ------------------------------------------------------------------ Fig. 4 -- Gibbs energy of association
fig, axs = plt.subplots(1, 2, figsize=(W2, 66 * MM))
ax = axs[0]
for g in GASES:
    T = np.array(LV[g]["T"])
    ax.plot(T, LV[g]["dG0"], ls=LS[g], color=COL[g], lw=1.1, label=GAS(g))
    ts = RF["%s|cm" % g]["Tstar"]
    ax.plot([ts], [0.0], MRK[g], color=COL[g], ms=4.5, mec=INK, mew=0.5, zorder=5)
ax.axhline(0, color=GREY, lw=0.5)
ax.set_xlim(0, 300)
ax.set_xlabel(r"$T$ (K)")
ax.set_ylabel(r"Δ$G$° ($\mathrm{kJ\,mol^{-1}}$)")
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.9))
label(ax, "a")
ax = axs[1]
# fraction of NH3 bound, x_c = K p/(p0 + K p), K = exp(-dG0/RT) from the direct sum (all J) or from q truncated
# at J <= 1; beam pressure 1e-6 bar; circles: NH3-Ar at the four temperatures of the virial measurements of
# Schramm et al. 1991, as upper limits: they give only "pressures below 0.1 MPa" and mole fractions of about
# 0.4-0.6, so the Ar partial pressure is at most 0.6 bar (no pressure is reported for each measurement)
xc = lambda K, pbar: K * pbar / (1.0 + K * pbar)
for g in ("Ar", "Kr"):
    T = np.array(LV[g]["T"])
    sel = (T >= 30) & (T <= 300)
    K = np.exp(-np.array(LV[g]["dG0"]) / (RG * T))
    K1 = np.exp(-np.array(LV[g]["dG0_J1"]) / (RG * T))
    ax.plot(T[sel], xc(K, 1e-6)[sel], "-", color=COL[g], lw=1.1, label="%s, all $J$" % GAS(g))
    ax.plot(T[sel], xc(K1, 1e-6)[sel], "--", color=COL[g], lw=1.1, label="%s, $J$ ≤ 1" % GAS(g))
T = np.array(LV["Ar"]["T"])
K = np.exp(-np.array(LV["Ar"]["dG0"]) / (RG * T))
Tm = np.array([238.15, 253.15, 273.15, 296.15])
Km = np.interp(Tm, T, K)
ym = xc(Km, 0.6)
ax.vlines(Tm, ym / 6.0, ym, color=INK, lw=0.7, zorder=4)                 # upper limits: stem and arrow head
ax.plot(Tm, ym / 6.0, "v", color=INK, ms=3.0, ls="none", zorder=4)
pts, = ax.plot(Tm, ym, "o", mfc=COL["Ar"], mec=INK, mew=0.6, ms=4.5, ls="none", zorder=5)
ax.text(267, ym[1] * 3.0, "≤ 0.6 bar Ar", fontsize=8, color=INK, ha="center", va="bottom")
ax.text(215, 3e-8, "$10^{-6}$ bar", fontsize=8, color=INK, ha="center", va="bottom")
ax.set_yscale("log")
ax.set_xlim(30, 300)
ax.set_ylim(1e-12, 1.0)
ax.set_xlabel(r"$T$ (K)")
ax.set_ylabel(r"fraction of NH$_3$ bound, $x_\mathrm{c}$")
h, lab = ax.get_legend_handles_labels()
ax.legend(h + [pts], lab + ["NH$_3$–Ar, $B_{12}$ measurements,\nupper limit"], loc="upper center",
          fontsize=8, labelspacing=0.25, bbox_to_anchor=(0.40, 0.99))
label(ax, "b")
fig.tight_layout(pad=0.4, w_pad=1.5)
save(fig, "Fig4.pdf")

# ------------------------------------------------------------------ Fig. 5 -- cross second virial coefficient
# (a) He, quantum corrections (p4_curves); (b) He and (c) Ar against the measurements (p6_b12_exp: Elias et al.
# 1986, Schramm et al. 1991, Glowka 1992; computed values on 150-450 K and at the measured temperatures)
P6 = json.load(open(os.path.join(D3, "p6_b12_exp.json")))
E6 = P6["exp"]


def p6_line(g, part, T0=None, T1=None):
    """(T, B12) from p6: isotropic potentials as Bcl + WK1 + WK2, full surface as Bcl_an + B_an^(1)."""
    T = [t for t in P6["T"] if (T0 is None or t >= T0) and (T1 is None or t <= T1)]
    d = P6[g][part]
    if part == "full":
        B = [d["%.2f" % t]["Bcl_an"] + d["%.2f" % t]["total"] for t in T]
    else:
        B = [d["%.2f" % t]["Bcl"] + d["%.2f" % t]["WK1"] + d["%.2f" % t]["WK2"] for t in T]
    return np.array(T), np.array(B)


def exp_points(ax, g, name, fmt, lab):
    e = E6[g][name]
    ax.errorbar(e["T"], e["B"], yerr=e["err"], fmt=fmt, color=INK, ms=4.0, capsize=2.0, elinewidth=0.7,
                capthick=0.7, label=lab)


EXPLAB = {"Elias1986": ("o", "Elias et al."), "Schramm1991": ("o", "Schramm et al."),
          "Glowka1992": ("v", "Główka")}
fig, axs = plt.subplots(1, 3, figsize=(W2, 84 * MM))
ax = axs[0]
H = CU["He"]
T = np.array(H["T"])
Bcl, B1, B2 = (np.array(H[k]) for k in ("Bcl", "WK1", "WK2"))
Tf = np.linspace(T.min(), T.max(), 300)
f = lambda y: CubicSpline(T, y)(Tf)
ax.plot(Tf, f(Bcl), "-", color=INK, lw=1.0, label="classical")
ax.plot(Tf, f(Bcl + B1), "--", color="#0072B2", lw=1.0, label=r"classical $+\,B^{(1)}$")
ax.plot(Tf, f(Bcl + B1 + B2), ":", color="#D55E00", lw=1.3, label=r"classical $+\,B^{(1)} + B^{(2)}$")
ax.plot(T, H["Bq"], "o", mfc="white", mec=INK, mew=0.8, ms=4.2, ls="none", label="Beth–Uhlenbeck")
ax.axhline(0, color=GREY, lw=0.5)
ax.set_xlabel(r"$T$ (K)")
ax.set_ylabel(r"$B_{12}$ ($\mathrm{cm^{3}\,mol^{-1}}$)")
ax.legend(loc="lower right")
label(ax, "a", GAS("He"))
ax = axs[1]
ax.plot(*p6_line("He", "full", 220), "-", color="#009E73", lw=1.3, label="full CCSD(T) surface")
ax.plot(*p6_line("He", "v00", 220), "--", color="#0072B2", lw=1.1, label="$v_{00}$ of the surface")
for name in ("Elias1986", "Glowka1992"):
    exp_points(ax, "He", name, *EXPLAB[name])
ax.set_xlim(225, 435)
ax.set_ylim(5, 27)
ax.set_xlabel(r"$T$ (K)")
ax.set_ylabel(r"$B_{12}$ ($\mathrm{cm^{3}\,mol^{-1}}$)")
label(ax, "b", GAS("He"))
ax = axs[2]
ax.plot(*p6_line("Ar", "full", 220), "-", color="#009E73", lw=1.3, label="full CCSD(T) surface")
ax.plot(*p6_line("Ar", "v00", 220), "--", color="#0072B2", lw=1.1, label="$v_{00}$ of the surface")
Ts = np.array(E6["Ar"]["Schramm1991"]["T"])
schm = np.array(E6["Ar"]["Schramm1991"]["B"]) - np.array([-17.3, -13.1, -10.8, -9.1])  # Schmuttenmaer 1994, Table VI
Tb = np.concatenate([Ts, E6["Ar"]["Glowka1992"]["T"]])
Vbeam = P.ILJ(13.60 * CM, 3.83, 9.0)
beam = [VI.B_classical(Vbeam, t, C6=13.60 * CM * 3.83**6, Rt=40.0, lo=0.8, hi=40.0) for t in Tb]
ax.plot(Tb, beam, "s", mfc="white", mec=GREY, mew=0.8, ms=4.0, ls="none", label="ILJ, beam well")
ax.plot(Ts, schm, "D", mfc="white", mec="#D55E00", mew=0.8, ms=3.8, ls="none", label="spectroscopic surface")
for name in ("Schramm1991", "Glowka1992"):
    exp_points(ax, "Ar", name, *EXPLAB[name])
ax.set_xlim(225, 435)
ax.set_xlabel(r"$T$ (K)")
ax.set_ylabel(r"$B_{12}$ ($\mathrm{cm^{3}\,mol^{-1}}$)")
label(ax, "c", GAS("Ar"))
# one legend for (b) and (c), below them: the filled circles are Elias et al. in (b) and Schramm et al. in (c)
h, lab = ax.get_legend_handles_labels()
lab = ["Elias et al. (b), Schramm et al. (c)" if x == "Schramm et al." else x for x in lab]
order = [lab.index(x) for x in ("full CCSD(T) surface", "$v_{00}$ of the surface", "ILJ, beam well",
                                "spectroscopic surface", "Elias et al. (b), Schramm et al. (c)", "Główka")]
fig.tight_layout(pad=0.4, w_pad=1.0, rect=(0, 0.17, 1, 1))
fig.legend([h[i] for i in order], [lab[i] for i in order], loc="lower center", ncol=3, fontsize=8,
           bbox_to_anchor=(0.6, 0.0), columnspacing=1.0, handlelength=2.2, labelspacing=0.3)
save(fig, "Fig5.pdf")
print("  beam ILJ:", ", ".join("%.2f at %.2f" % (b, t) for b, t in zip(beam, Tb)))

# ------------------------------------------------------------------ Fig. 6 -- sensitivity to the level of theory
HI = json.load(open(os.path.join(D3, "p3_hierarchy_v0.json")))
fig, axs = plt.subplots(1, 2, figsize=(W2, 66 * MM))
ax = axs[0]
for g in GASES:
    for k, v in HI[g].items():
        if "K90" not in v:
            continue
        sapt = k.startswith("sapt")
        ax.plot(v["De"], np.log10(v["K90"]), MRK[g], color=COL[g], ms=3.6, mec=COL[g],
                mfc=COL[g] if sapt else "white", mew=0.7, ls="none")
    ax.plot([], [], MRK[g], color=COL[g], ms=4, ls="none", label=GAS(g))
ax.plot([], [], "o", color=GREY, ms=4, ls="none", label="SAPT")
ax.plot([], [], "o", mfc="white", mec=GREY, mew=0.7, ms=4, ls="none", label="MP2, MP4, CCSD, CCSD(T)")
ax.set_xlabel(r"$D_e$ of $V_0$ (meV)")
ax.set_ylabel(r"log$_{10}\,K$ (90 K)")
ax.legend(loc="lower right", fontsize=8, labelspacing=0.3)
label(ax, "a")
ax = axs[1]
ax.axhspan(-43.0 - 6.0, -43.0 + 6.0, color="#e6e6e6", lw=0, zorder=0)
ax.axhline(-43.0, color=GREY, lw=0.6, zorder=1)
ax.axhspan(-39.3 - 3.0, -39.3 + 3.0, facecolor="none", edgecolor=GREY, hatch="////", lw=0, zorder=0)
ax.axhline(-39.3, color=GREY, lw=0.6, ls="--", zorder=1)
ax.fill_between([], [], color="#e6e6e6", lw=0, label="Schramm et al., 296.15 K")
ax.fill_between([], [], facecolor="none", edgecolor=GREY, hatch="////", lw=0, label="Główka, 298.15 K")
for k, v in HI["Ar"].items():
    if "B296" not in v:
        continue
    sapt = k.startswith("sapt")
    ax.plot(v["De"], v["B296"], "^", color=COL["Ar"], ms=3.8, mfc=COL["Ar"] if sapt else "white", mew=0.7, ls="none")
v00 = RF["Ar|cm"]
ax.plot([v00["De_meV"]], [v00["B"]["296.15"]["Bcl"]], "*", color=INK, ms=7, ls="none", label="$v_{00}$, CCSD(T) surface")
ax.set_ylim(-55, 52)
ax.set_xlabel(r"$D_e$ (meV)")
ax.set_ylabel(r"$B_{12}$ (296.15 K) ($\mathrm{cm^{3}\,mol^{-1}}$)")
ax.legend(loc="upper right", fontsize=8, labelspacing=0.3)
label(ax, "b", GAS("Ar"))
fig.tight_layout(pad=0.4, w_pad=1.5)
save(fig, "Fig6.pdf")


# ================================================================== SI figures
from scipy.linalg import eigh


def ilj(R, eps, Rm, beta):
    x = R / Rm
    n = beta + 4 * x**2
    return eps * (6 / (n - 6) * x**(-n) - n / (n - 6) * x**(-6))


def ryd6(R, De, Re, *c):
    rho = R - Re
    return -De * (1 + sum(ci * rho**(i + 1) for i, ci in enumerate(c))) * np.exp(-c[0] * rho)


def lj(R, eps, sig):
    return 4 * eps * ((sig / R)**12 - (sig / R)**6)


# ------------------------------------------------------------------ Fig. S1 -- analytical fits (as compare_potentials.py)
FITC = {"ILJ": "#0072B2", "Ryd6": "#009E73", "LJ": "#D55E00"}
FITM = {"ILJ": "o", "Ryd6": "s", "LJ": "^"}
fig, axs = plt.subplots(2, 2, figsize=(W2, 112 * MM))
for k, g in enumerate(("Ar", "Kr")):
    a = AJ[g]
    R, E = np.array(a["R"]), np.array(a["E"])
    ax = axs[0, k]
    for f, p, lab in ((ilj, a["ILJ"], "ILJ"), (ryd6, a["Ryd6"], "Ryd6"), (lj, a["LJ"], "LJ")):
        ax.plot(R, f(R, *p) - E, "-", marker=FITM[lab], ms=2.6, lw=0.9, color=FITC[lab], label=lab)
    ax.axhline(0, color=GREY, lw=0.5)
    ax.set_xlim(3.2, 8.0)
    ax.set_ylim(-0.8, 0.8)
    ax.set_xlabel(r"$R$ (Å)")
    ax.set_ylabel("fit $-$ ab initio (meV)")
    label(ax, "ab"[k], GAS(g))
    if k == 0:
        ax.legend(loc="lower right")
    ax = axs[1, k]
    Rl = np.linspace(6.5, 15.0, 200)
    ax.plot(Rl, -a["C6_meVA6"] / Rl**6, "-", color=INK, lw=1.3, label=r"$-C_6/R^6$ (SAPT tails)")
    for f, p, lab in ((ilj, a["ILJ"], "ILJ"), (ryd6, a["Ryd6"], "Ryd6")):
        ax.plot(Rl, f(Rl, *p), "--" if lab == "ILJ" else ":", lw=1.2, color=FITC[lab], label=lab)
    ax.plot(R[R > 6.5], E[R > 6.5], "o", mfc="white", mec=GREY, mew=0.7, ms=3.2, ls="none", label="ab initio")
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_xlim(6.5, 15.0)
    ax.set_xlabel(r"$R$ (Å)")
    ax.set_ylabel(r"$V$ (meV)")
    label(ax, "cd"[k], GAS(g))
    if k == 0:
        ax.legend(loc="upper left", fontsize=8, labelspacing=0.3)
fig.tight_layout(pad=0.4, w_pad=1.5, h_pad=1.0)
save(fig, "FigS1.pdf")

# ------------------------------------------------------------------ Fig. S2 -- radial grid and the ground level of He
HB2 = 16.857629
MUHE = 4.002602 * 17.0305 / (4.002602 + 17.0305)
GB = json.load(open(os.path.join(D3, "p5_gubbels.json")))["v00"]["rho0"]["C6"] * 219474.6313632 * 0.529177210903**6
Vhe = P.Spline(np.array(LV["grid"]["He"]["R"]), np.array(LV["grid"]["He"]["V"]), c6=GB)
Vf = lambda R: Vhe(np.atleast_1d(R))


def dvr0(V, m, a, b, N):
    x = np.linspace(a, b, N + 2)[1:-1]
    dx = x[1] - x[0]
    i = np.arange(N)
    d = i[:, None] - i[None, :]
    with np.errstate(divide="ignore"):
        Tm = np.where(d == 0, np.pi**2 / 3, 2.0 * (-1.0)**d / d.astype(float)**2)
    e, c = eigh(HB2 / m / dx**2 * Tm + np.diag(V(x)), subset_by_index=[0, 0])
    return e[0], c[:, 0] / np.sqrt(dx), x


fig, ax = plt.subplots(figsize=(W1, 62 * MM))
R = np.linspace(2.9, 9.0, 500)
ax.plot(R, Vf(R), "-", color=INK, lw=1.0, label="reference potential")
for (a0, N, col, ls, lab) in ((2.2, 1110, "#0072B2", "-", "grid from 2.2 Å"), (3.15, 5000, "#D55E00", "--", "grid from 3.15 Å")):
    e, c, x = dvr0(Vf, MUHE, a0, 30.0, N)
    psi = c if c[np.argmax(np.abs(c))] > 0 else -c
    ax.plot(x, e + 12 * psi**2, ls, color=col, lw=1.1, label="%s, $E$ = %.2f cm$^{-1}$" % (lab, e))
    ax.axhline(e, color=col, lw=0.6, ls=":")
ax.axvspan(2.9, 3.15, color="#ececec", lw=0)
ax.set_xlim(2.9, 9.0)
ax.set_ylim(-20, 55)
ax.set_xlabel(r"$R$ (Å)")
ax.set_ylabel(r"$V$ ($\mathrm{cm^{-1}}$); shifted density")
ax.legend(loc="upper right", fontsize=8)
save(fig, "FigS2.pdf")

# ------------------------------------------------------------------ Fig. S3 -- closed forms against the direct sum (Ar)
T = np.array(LV["Ar"]["closed_T"])
CF = LV["Ar"]["closed"]
SIX = (("Q1", "$Q_1$, Baggio et al.", "-"), ("Q2", "$Q_2$, separable rotor", "--"),
       ("Q3", "$Q_3$, Buluggiu–Foglia", "-."), ("Q4", "$Q_4$, Allison, distortion", ":"),
       ("Q5", "$Q_5$, Allison, harmonic", (0, (5, 1.5, 1, 1.5, 1, 1.5))), ("Q6", "$Q_6$, RRHO", (0, (1, 1))))
CLR = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
fig, ax = plt.subplots(figsize=(W1, 100 * MM))
for (k, lab, ls), col in zip(SIX, CLR):
    ax.plot(T, [c[k] for c in CF], ls=ls, color=col, lw=1.1, label=lab)
ax.plot(T, [c["no2J+1"] for c in CF], "-", color=GREY, lw=1.0, label="direct sum without $2J+1$")
ax.axhline(1, color=INK, lw=0.6)
ax.set_yscale("log")
ax.set_xlim(0, 300)
ax.set_xlabel(r"$T$ (K)")
ax.set_ylabel(r"$q_\mathrm{formula}/q_\mathrm{direct}$")
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), fontsize=8, labelspacing=0.25, ncol=2,
          columnspacing=1.0, handlelength=2.4)
fig.tight_layout(pad=0.4)
save(fig, "FigS3.pdf")

# ------------------------------------------------------------------ Fig. S4 -- B12 of SAPT2+3 against experiment
# p6_b12_exp: Legendre V0 of the SAPT2+3 curves (largest basis set), Legendre V0 of the CCSD(T) site curves
# (both R from N), and v00 of the surfaces (c.m.), all as Bcl + WK1 + WK2; measurements where they exist
SAPTLAB = {"He": "SAPT2+3/aug-cc-pV5Z", "Ne": "SAPT2+3/aug-cc-pVQZ", "Ar": "SAPT2+3/aug-cc-pVQZ",
           "Kr": "SAPT2+3/aug-cc-pVQZ"}
fig, axs = plt.subplots(2, 2, figsize=(W2, 125 * MM))
for ax, g, let in zip(axs.flat, GASES, "abcd"):
    ax.plot(*p6_line(g, "V0sapt", 150), "-", color=COL[g], lw=1.3, label="$V_0$, " + SAPTLAB[g])
    ax.plot(*p6_line(g, "V0cc", 150), "--", color=GREY, lw=1.1, label="$V_0$, CCSD(T) site curves")
    ax.plot(*p6_line(g, "v00", 150), ":", color=INK, lw=1.3, label="$v_{00}$, CCSD(T) surface")
    for name in E6.get(g, {}):
        exp_points(ax, g, name, *EXPLAB[name])
    ax.set_xlim(145, 455)
    ax.set_xlabel(r"$T$ (K)")
    ax.set_ylabel(r"$B_{12}$ ($\mathrm{cm^{3}\,mol^{-1}}$)")
    h, lab = ax.get_legend_handles_labels()
    if g in E6:          # panels with measurements: legend of the points only, in an empty corner
        k = [i for i, x in enumerate(lab) if x in ("Elias et al.", "Schramm et al.", "Główka")]
        ax.legend([h[i] for i in k], [lab[i] for i in k], loc="lower left" if g == "He" else "lower right",
                  fontsize=8, labelspacing=0.3)
    else:                # Ne and Kr: legend of the three lines (the same styles are used in every panel)
        ax.legend(loc="lower right", fontsize=8, labelspacing=0.3, handlelength=2.2)
    if g == "He":
        ax.set_ylim(3, 28)
    label(ax, let, GAS(g))
fig.tight_layout(pad=0.4, w_pad=1.5, h_pad=1.2)
save(fig, "FigS4.pdf")
for g in GASES:
    print("  %s V0 SAPT2+3 vs v00 at 296.15 K: %.2f vs %.2f" % (g, p6_line(g, "V0sapt", 296.15, 296.15)[1][0],
                                                             p6_line(g, "v00", 296.15, 296.15)[1][0]))
