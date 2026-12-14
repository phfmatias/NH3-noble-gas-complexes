# Ammonia–noble gas complexes from SAPT and CCSD(T) potentials

Data and scripts for the article

> S. F. de Brito, P. H. F. Matias, M. R. Barbosa, H. C. B. de Oliveira, and D. F. Scalabrini-Machado,
> *Rovibrational states, association equilibria, and cross second virial coefficients of ammonia–noble
> gas complexes from SAPT and CCSD(T) potentials* (submitted).

The repository holds the curated interaction-energy curves of NH3–He, NH3–Ne, NH3–Ar, and NH3–Kr, the
results computed from them, and the scripts that write the numbers, tables, supplementary data files, and
figures of the article.

## Contents

| Folder | Content |
|---|---|
| `Workflow_NH3Ng/data/` | Curated interaction-energy curves along the three approach directions (sites) for every gas, method, and basis set, one CSV per curve (`<gas>/<method>_<basis>_s<k>.csv`, R in Å, E in meV, with the SAPT components for the SAPT curves), the three-site means (`*_mean.csv`), the index of the curves (`index.csv`), and JSON files with the fits (`fits.json`), bound levels (`levels.json`), constants (`constants.json`), thermodynamics (`thermo.json`), virial coefficients (`virial.json`), and the method/basis hierarchy (`hierarchy.json`) |
| `Workflow_NH3Ng/scripts/` | Scripts that wrote the JSON files of `data/` (`11_fits.py`, `12_levels.py`, `13_constants.py`, `14_partition_thermo.py`, `15_virial.py`, `16_hierarchy.py`) and the test run of DVRKing (`18_dvrking_tests.py`) |
| `Workflow_NH3Ng/maple/` | Maple 18 worksheets that check the analytical expressions used in the codes (`00_checker.mpl` is read by the others) |
| `Workflow_NH3Ng/output/` | Logs of those scripts and worksheets, and of the curation of the raw curves (`10_curation.txt`) |
| `paper/analysis/scripts/` | Scripts that compute the results reported in the article |
| `paper/analysis/data_p3/` | Their results (JSON) and logs |
| `paper/figures/` | `make_figures.py`, which draws the figures of the article (Figs. 1–6) and of the SI (Figs. S1–S4) |

The figures, the supplementary tables, and SI files 2 and 3 are published with the article and are not
stored here: the scripts write them again (identical to the published ones) from the files above, into
`paper/figures/`, `paper/analysis/sections/`, and `paper/analysis/SI_data/`.

The nuclear-dynamics, thermodynamic, and virial calculations use DVRKing (sinc DVR, partition function,
association thermodynamics, second virial coefficients), which has its own repository,
https://github.com/rafaelfv27/DVRKing, and is not copied here. Clone it into the root of this repository
(the scripts look for its modules in `DVRKing/`, or in the folder given by the environment variable
`DVRKING`) at the commit used to check the scripts:

```
git clone https://github.com/rafaelfv27/DVRKing.git
git -C DVRKing checkout 0cc8375
```

## Requirements

- Python 3 with numpy, scipy, and matplotlib (versions in `requirements.txt`).
- gfortran on the PATH for `p5_gubbels.py`, which compiles the Fortran routine of the NH3–He surface.
- Maple 18 only for the worksheets in `Workflow_NH3Ng/maple/`.

## Published data read by the scripts

The CCSD(T) surfaces come from the supplementary material of three articles. That material is not
redistributed here. Download it from the article pages and put the three files in one folder, called
`SUPP` below.

| File in `SUPP` | Source |
|---|---|
| `abinitio.txt` (extracted from `224303_1_supplements.zip`) | NH3–Ar ab initio points. J. Loreau, J. Liévin, Y. Scribano, and A. van der Avoird, J. Chem. Phys. 141, 224303 (2014), https://doi.org/10.1063/1.4903047 |
| `184303_1_supplements.zip` (kept zipped) | NH3–Ne and NH3–Kr ab initio points. J. Loreau and A. van der Avoird, J. Chem. Phys. 143, 184303 (2015), https://doi.org/10.1063/1.4935259 |
| `074301_1_supplements.zip` (kept zipped) | NH3–He surface (Fortran routine). K. B. Gubbels, S. Y. T. van de Meerakker, G. C. Groenenboom, G. Meijer, and A. van der Avoird, J. Chem. Phys. 136, 074301 (2012), https://doi.org/10.1063/1.3683219 |

## How to run

From `paper/analysis`, in this order. The times are those of the logs, on an 8-core laptop.

```
python scripts/p3_compute.py               # ~10 min
python scripts/p3_quasibound.py            # ~8 min
python scripts/p3_hierarchy_v0.py          # ~14 min
python scripts/p3_hierarchy_split.py       # seconds
python scripts/p5_gubbels.py SUPP          # needs gfortran
python scripts/p4_loreau.py SUPP           # ~5 min
python scripts/p4_reference.py SUPP        # ~7 min
python scripts/p4_levels.py SUPP
python scripts/p4_curves.py SUPP           # ~5 min
python scripts/p5_quantum_aniso.py SUPP    # ~4 min
python scripts/p6_b12_exp.py SUPP          # ~22 min
python scripts/tables_si.py                # seconds
python scripts/compare_potentials.py       # seconds
python scripts/si_p4_data.py               # seconds
python scripts/si_site_data.py             # seconds
```

Then `python paper/figures/make_figures.py` (about 20 s) writes the figures to `paper/figures/`. Each script states its inputs and outputs in its docstring. Most of them first
reproduce published or previously stored values and print the result of that check in the log.

| Output | Written by | Used for |
|---|---|---|
| `data_p3/p3_results.json` | `p3_compute.py` | well depths and positions of the SAPT curves (mean and Legendre isotropic term), isotopic constants, tail coefficients |
| `data_p3/p3_quasibound.json` | `p3_quasibound.py` | quasibound states |
| `data_p3/p3_hierarchy_v0.json`, `p3_hierarchy_split.json` | `p3_hierarchy_v0.py`, `p3_hierarchy_split.py` | observables of every curve of the method/basis hierarchy, method and basis effects |
| `data_p3/p5_gubbels.json`, `gubbels_rho111405.txt` (not stored: values of the published surface) | `p5_gubbels.py` | NH3–He surface at the reference umbrella angle |
| `data_p3/p4_loreau.json` | `p4_loreau.py` | isotropic terms of the CCSD(T) surfaces in the two frames, three-site constructions |
| `data_p3/p4_reference.json`, `p4_levels.json`, `p4_curves.json` | `p4_reference.py`, `p4_levels.py`, `p4_curves.py` | bound states, constants, thermodynamics, and B12 of the reference potentials |
| `data_p3/p5_quantum_aniso.json` | `p5_quantum_aniso.py` | classical B12 of the full surfaces and its first quantum correction |
| `data_p3/p6_b12_exp.json` | `p6_b12_exp.py` | B12 at the temperatures of the measurements and on a 150–450 K grid |
| `sections/si_wells.tex`, `si_hierarchy.tex` | `tables_si.py` | supplementary tables of well depths and of the hierarchy |
| `sections/tbl_compare.tex` | `compare_potentials.py` | supplementary table comparing the representations of the potential |
| `sections/si_components.tex`, `SI_data/NH3Ng_isotropic_potentials.csv` | `si_p4_data.py` | supplementary table of tail coefficients and SAPT components, SI file 3 |
| `SI_data/NH3Ng_site_curves.csv` | `si_site_data.py` | SI file 2 |
| `paper/figures/*.pdf` | `make_figures.py` | Figs. 1–6 and S1–S4 |

## Notes

- The Workflow scripts 12, 13, 16, and 18 read only `data/`. Scripts 11, 14, and 15 also compare with
  the raw Psi4 curves and with earlier fits, which are not part of this repository, so they do not run
  to the end from it. They are included to document how the JSON files of `data/` were made.
- `p4_reference.json` was assembled from the full run (`p4_reference.log`) and two runs restricted to
  NH3–He (`p4_reference_he.log`, `p4_reference_he2.log`). A full run of the current script recomputes
  every entry.
- In the logs, absolute local paths were shortened to paths relative to the repository root.
- The results were computed with an earlier copy of DVRKing whose modules had Portuguese names. Run
  with the public commit 0cc8375, the scripts reproduce every bound level, constant, partition function,
  thermodynamic quantity, and virial coefficient (`p3_results.json` and `p3_hierarchy_v0.json` within a
  relative 1e-8, `constants.json` and `hierarchy.json` exactly). The only change is in the phase-shift
  resonances of the quasibound states (`scattering.resonance_scan` now merges consecutive phase jumps):
  their positions move by up to 1e-4 and their widths by up to 2 % (relative), which changes the weight
  of the quasibound states in q by about 1e-6 (relative) and none of the numbers in the article.
  `levels.json`, `p3_quasibound.json`, and the logs of script 12 keep the values of the original run.
- The header and caption of `tbl_compare.tex` were edited by hand in the article. Its numbers are the ones
  written by `compare_potentials.py`, which also draws a residual plot in `paper/analysis/figures/` that
  the article does not use.
- `gubbels_rho111405.txt` is read by `p5_quantum_aniso.py` and `p6_b12_exp.py`, which need `SUPP` anyway:
  run `p5_gubbels.py SUPP` first.

## License

The code (Python scripts and Maple worksheets) is released under the MIT License (`LICENSE`), and the
data (curves, results, tables, logs, and figures) under CC BY 4.0 (`LICENSE-DATA`). DVRKing has its own
repository and terms.

## How to cite

Cite the article above and the archived version of this repository (DOI to be added).
