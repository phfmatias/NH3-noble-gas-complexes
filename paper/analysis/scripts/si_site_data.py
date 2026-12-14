#!/usr/bin/env python3
"""si_site_data.py -- machine-readable Supporting Information: every site curve.

Collects the curated site curves (Workflow_NH3Ng/data/<gas>/<method>_<basis>_s<k>.csv, listed
in data/index.csv) into one long-format CSV for submission with the SI:

    SI_data/NH3Ng_site_curves.csv
    gas, method, basis, site, R_angstrom, E_int_meV, E_elst_meV, E_exch_meV, E_ind_meV, E_disp_meV

The SAPT components are given for the SAPT curves only (empty for MP2, MP4, CCSD, CCSD(T)); they
sum to E_int. Values are copied as stored (no reformatting). Usage (from paper/analysis):
    python scripts/si_site_data.py
"""
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ANALYSIS = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(ANALYSIS))
DATA = os.path.join(ROOT, "Workflow_NH3Ng", "data")
OUT = os.path.join(ANALYSIS, "SI_data")

METHOD = {"sapt0": "SAPT0", "sapt2": "SAPT2", "sapt2+": "SAPT2+", "sapt2+(3)": "SAPT2+(3)",
          "sapt2+3": "SAPT2+3", "mp2": "MP2", "mp4": "MP4", "ccsd": "CCSD", "ccsd(t)": "CCSD(T)"}
BASIS = {"jun-cc-pvdz": "jun-cc-pVDZ", "jun-cc-pvtz": "jun-cc-pVTZ", "aug-cc-pvdz": "aug-cc-pVDZ",
         "aug-cc-pvtz": "aug-cc-pVTZ", "aug-cc-pvqz": "aug-cc-pVQZ", "aug-cc-pv5z": "aug-cc-pV5Z"}
GASES = ("He", "Ne", "Ar", "Kr")
ORDER_M = list(METHOD)
ORDER_B = list(BASIS)

rows = [r for r in csv.DictReader(open(os.path.join(DATA, "index.csv"), newline=""))
        if r["site"] in ("s1", "s2", "s3")]          # the three-site means are derived data
rows.sort(key=lambda r: (GASES.index(r["gas"]), ORDER_M.index(r["method"]), ORDER_B.index(r["basis"]),
                         r["site"]))
os.makedirs(OUT, exist_ok=True)
fn = os.path.join(OUT, "NH3Ng_site_curves.csv")
ncurves = npts = 0
maxdev = 0.0
with open(fn, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["gas", "method", "basis", "site", "R_angstrom", "E_int_meV", "E_elst_meV", "E_exch_meV",
                "E_ind_meV", "E_disp_meV"])
    for r in rows:
        src = os.path.join(DATA, r["gas"], "%s_%s_%s.csv" % (r["method"], r["basis"], r["site"]))
        pts = list(csv.DictReader(open(src, newline="")))
        assert len(pts) == int(r["npts"]), src
        for p in pts:
            comp = [p.get(k, "") for k in ("elst_meV", "exch_meV", "ind_meV", "disp_meV")]
            if all(comp):
                maxdev = max(maxdev, abs(sum(float(c) for c in comp) - float(p["E_meV"])))
            w.writerow([r["gas"], METHOD[r["method"]], BASIS[r["basis"]], r["site"][1],
                        p["R_angstrom"], p["E_meV"]] + comp)
        ncurves += 1
        npts += len(pts)
print("wrote %s: %d site curves, %d points; max |sum of SAPT components - E_int| = %.1e meV"
      % (os.path.relpath(fn, ANALYSIS), ncurves, npts, maxdev))
