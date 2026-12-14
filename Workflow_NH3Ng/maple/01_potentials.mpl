# =====================================================================
#  01_potentials.mpl   (Workflow_NH3Ng)
#
#  The three analytic forms of the article (LJ, ILJ, Ryd6) checked:
#  the printed form against the correct form, minimum, derivative, curvature
#  and asymptotic behavior (effective C6, C8 of the ILJ). At the end, the
#  numbers with the student's parameters and Pirani's.
#  Units: R in angstrom, energy in the unit of the parameter (meV).
#  Pure ASCII.
# =====================================================================
interface(prettyprint = 0, warnlevel = 0):
read "maple/00_checker.mpl":
HEADING("01 - LJ, ILJ AND RYD6 POTENTIALS: CORRECT FORM, MINIMUM, CURVATURE, TAIL"):

# ---------------------------------------------------------------------
SECTION("1. Lennard-Jones: the printed form De[(s/R)^12 - (s/R)^6] against 4 eps[...]"):
Vpap := De*((s/R)^12 - (s/R)^6):
Rm_pap := solve(diff(Vpap, R) = 0, R):
Rm1 := select(r -> is(r > 0) or type(r, positive) or (evalf(eval(r, s = 1)) > 0 and Im(evalf(eval(r, s = 1))) = 0), [Rm_pap])[1]:
printf("      printed form: minimum at R = %a,  V(Rmin) = %a\n", simplify(Rm1, symbolic), simplify(eval(Vpap, R = Rm1), symbolic)):
CHECK("printed form: the minimum is at R = 2^(1/6) s", simplify(Rm1 - 2^(1/6)*s, symbolic)):
CHECK_ERRATUM("printed form: V(Rmin) is NOT -De (it is -De/4): the factor 4 is missing",
             simplify(eval(Vpap, R = 2^(1/6)*s) + De, symbolic)):
VLJ := 4*eps*((s/R)^12 - (s/R)^6):
CHECK("correct form 4 eps[...]: V(2^(1/6) s) = -eps", simplify(eval(VLJ, R = 2^(1/6)*s) + eps, symbolic)):
CHECK("correct form: V'(2^(1/6) s) = 0", simplify(eval(diff(VLJ, R), R = 2^(1/6)*s), symbolic)):
kLJ := simplify(eval(diff(VLJ, R, R), R = 2^(1/6)*s), symbolic):
CHECK("LJ curvature: V''(Rm) = 72 eps / Rm^2 (Rm = 2^(1/6) s)", simplify(kLJ - 72*eps/(2^(1/6)*s)^2, symbolic)):
NOTE("The student's spreadsheet gives 'epsilon' and 'sigma' for the LJ; the epsilon values (~ De of the ILJ) show"):
NOTE("that the fit used the form with the factor 4. The error is only in the printed equation (eq. 12 of the article)."):

# ---------------------------------------------------------------------
SECTION("2. ILJ: the printed form -De[6/(n-6)(R/Re)^n - n/(n-6)(R/Re)^6] against Pirani's"):
nR := beta + 4*x^2:                        # x = R/Rm
Vpap2 := -De*(6/(nR - 6)*x^nR - nR/(nR - 6)*x^6):
CHECK_ERRATUM("printed form: V(Re) is NOT -De (it gives +De: global sign flipped)",
             simplify(eval(Vpap2, x = 1) + De)):
CHECK("printed form: V(Re) = +De (confirms the flipped sign)", simplify(eval(Vpap2, x = 1) - De)):
lim_pap := limit(eval(Vpap2, [De = 1, beta = 9]), x = infinity):
printf("      printed form, R -> infinity (De = 1, beta = 9): V -> %a\n", lim_pap):
CHECK("printed form diverges for R -> infinity (ratio R/Re instead of Re/R)", `if`(lim_pap = -infinity or lim_pap = infinity, 0, 1)):
m := 6:
VILJ := eps*(m/(nR - m)*x^(-nR) - nR/(nR - m)*x^(-m)):
CHECK("correct ILJ (Pirani 2008): V(Rm) = -eps", simplify(eval(VILJ, x = 1) + eps)):
dV := diff(VILJ, x):
CHECK("ILJ: V'(Rm) = 0 even with R-dependent n (the dn/dR term cancels at x = 1)", simplify(eval(dV, x = 1))):
d2V := simplify(eval(diff(VILJ, x, x), x = 1)):
printf("      ILJ: Rm^2 V''(Rm)/eps = %a\n", factor(d2V/eps)):
CHECK("ILJ: Rm^2 V''(Rm) = 6 (beta + 4) eps -- the dn/dR terms also cancel in the curvature",
      simplify(d2V - 6*(beta + 4)*eps)):
NOTE("Reduced curvature k* = Rm^2 V''/eps = 6(beta+4) = 6 n(Rm): that of LJ(n,6) with n frozen at n(Rm)."):
NOTE("beta = 8 gives k* = 72, that of LJ(12,6). The article calls beta the 'reduced force constant': it is 6(beta+4)."):
CHECK("with beta = 8: k* = 72 (the curvature of LJ 12-6)", simplify(eval(d2V/eps, beta = 8) - 72)):
Vfix := eps*(m/(nf - m)*x^(-nf) - nf/(nf - m)*x^(-m)):
d2fix := simplify(eval(diff(Vfix, x, x), x = 1)):
CHECK("LJ(n,6) with fixed n: Rm^2 V''/eps = 6 n", simplify(d2fix/eps - 6*nf)):
d3V := simplify(eval(diff(VILJ, x, x, x), x = 1)):
d3fix := simplify(eval(eval(diff(Vfix, x, x, x), x = 1), nf = beta + 4)):
printf("      ILJ: Rm^3 V'''(Rm)/eps = %a ;  LJ(n,6) with n = beta+4: %a\n", factor(d3V/eps), factor(d3fix/eps)):
CHECK_CTRL("control: in the THIRD derivative dn/dR no longer cancels (ILJ <> LJ(n,6) in the anharmonicity)",
      simplify(d3V - d3fix)):

# ---------------------------------------------------------------------
SECTION("3. ILJ: long-range tail (effective C6 and C8)"):
# the term x^(-n) = exp(-(beta + 4x^2) ln x) decays faster than any power
CHECK("x^(-n(x)) * x^p -> 0 for x -> infinity (p = 20): the repulsive term does not enter the tail",
      limit(x^(-(beta + 4*x^2))*x^20, x = infinity) assuming beta > 0):
tail := series(-eps*nR/(nR - m)*x^(-m), x = infinity, 12):
printf("      tail: %a\n", convert(tail, polynom)):
c6 := coeff(convert(tail, polynom), x, -6):
c8 := coeff(convert(tail, polynom), x, -8):
c10 := coeff(convert(tail, polynom), x, -10):
CHECK("effective C6 = eps Rm^6 (coefficient of x^-6 = -eps)", simplify(c6 + eps)):
CHECK("effective C8 = (3/2) eps Rm^8", simplify(c8 + 3*eps/2)):
CHECK("effective C10 = -(3/8)(beta - 6) eps Rm^10", simplify(c10 - 3*(beta - 6)*eps/8)):
NOTE("Hence the ILJ fixes C8/C6 = (3/2) Rm^2 independently of the system: it is a model tail, not ab initio."):

# ---------------------------------------------------------------------
SECTION("4. Extended Rydberg: -De[1 + sum c_i rho^i] exp(-c1 rho), rho = R - Re"):
P6 := 1 + add(c||i*rho^i, i = 1 .. 6):
Vr := -De*P6*exp(-c1*rho):
CHECK("Ryd6: V(Re) = -De", simplify(eval(Vr, rho = 0) + De)):
CHECK("Ryd6: V'(Re) = 0 (the c1 of the polynomial cancels the c1 of the exponential)", simplify(eval(diff(Vr, rho), rho = 0))):
CHECK("Ryd6: V''(Re) = De (c1^2 - 2 c2)", simplify(eval(diff(Vr, rho, rho), rho = 0) - De*(c1^2 - 2*c2))):
Vabs := -De*P6*exp(-abs(c1)*rho):
dabs := eval(diff(Vabs, rho), rho = 0):
CHECK("with exp(-|c1| rho) and c1 > 0 everything is the same", simplify(dabs) assuming c1 > 0):
CHECK_CTRL("control: with exp(-|c1| rho) and c1 < 0, V'(Re) <> 0 (Re is no longer a minimum)",
             simplify(dabs) assuming c1 < 0):
CHECK("  ... and the value is exactly De(|c1| - c1) = -2 De c1 = 2 De |c1| for c1 < 0", simplify(dabs + 2*De*c1) assuming c1 < 0):
NOTE("All Ryd6 fits of the spreadsheet have c1 > 0 (1.67 to 2.09): the |c1| of the article is harmless, but unnecessary."):

# ---------------------------------------------------------------------
SECTION("5. Numbers: unit conversion and the parameters used in LEVEL"):
Digits := 15:
h := 6.62607015e-34: cc := 2.99792458e10: e0 := 1.602176634e-19:
meV_cm := evalf(1e-3*e0/(h*cc)):
printf("      1 meV = %.10f cm^-1 (the student used 8.066: relative error %.2e)\n", meV_cm, (8.066 - meV_cm)/meV_cm):
CHECK("1 meV = 8.0655439 cm^-1 (CODATA 2018)", `if`(abs(meV_cm - 8.0655439) < 1e-7, 0, 1)):
# LEVEL's ILJ (Ar): D = 106.318571 cm-1 = 13.1810776 meV x 8.066; Rm = 3.865386; beta = 8.566744
bAr := 8.566744: kAr := 6*(bAr + 4):
muAr := 39.948*17.0305/(39.948 + 17.0305):
KAr := evalf((h/(2*Pi))^2/(2*1.66053906660e-27*1e-20)/(h*cc)/muAr):
weAr := evalf(sqrt(2*KAr*kAr*106.318571/3.865386^2)):
printf("      Ar (LEVEL input): kILJ = %.4f; hbar^2/(2 mu) = %.6f cm^-1 A^2; harmonic we = sqrt(2 K V'') = %.4f cm^-1
", kAr, KAr, weAr):
# the same frequency in SI: (1/2 pi c) sqrt(k/mu), with k in J/m^2 and mu in kg
kSI := evalf(kAr*106.318571/3.865386^2*h*cc*1e20): muSI := evalf(muAr*1.66053906660e-27):
weSI := evalf(sqrt(kSI/muSI)/(2*Pi*cc)):
printf("      cross-check in SI: (1/2 pi c) sqrt(k/mu) = %.4f cm^-1
", weSI):
CHECK("hbar we = sqrt(2 K V'') (units of cm^-1 and A) agrees with (1/2 pi c) sqrt(k/mu) in SI",
      `if`(abs(weAr - weSI) < 1e-8, 0, 1)):
CHECK_CTRL("control: the form 2 sqrt(K V'') gives sqrt(2) times the right value",
      `if`(abs(evalf(2*sqrt(KAr*kAr*106.318571/3.865386^2)) - weSI) < 1e-3, 0, 1)):
CHECK("Ar: harmonic we of the ILJ, sqrt(2 K V''), agrees to 1 percent with the we from the 4 levels (39.0785)",
      `if`(abs(weAr - 39.0785)/39.0785 < 0.01, 0, 1)):
NOTE("For Ar the we from the first four levels is practically the harmonic frequency; the anharmonicity"):
NOTE("of the shallow well is in wexe and weye and in the fact that the truncated series does not reach the threshold (script 13)."):
# C6 = eps Rm^6: Pirani's He (2.45 meV, 3.70 A) in eV A^6 and in atomic units
Eh_eV := 27.211386245988: a0 := 0.529177210903:
c6He := 2.45e-3*3.70^6:
printf("      C6(He, Pirani) = eps Rm^6 = %.4f eV A^6 = %.4f Eh a0^6\n", c6He, c6He/(Eh_eV*a0^6)):
CHECK("Pirani's C6 for He = 6.29 eV A^6 (the value of Table 3 of the article)", `if`(abs(c6He - 6.286) < 0.005, 0, 1)):
printf("      1 Eh a0^6 = %.6f eV A^6; hence 11.12 a.u. = %.4f eV A^6\n", Eh_eV*a0^6, 11.12*Eh_eV*a0^6):
CHECK("the spreadsheet gives 'Cdisp Theory' = 6.64 and 'Cdisp exptl' = 11.12: they are the SAME C6 in eV A^6 and in a.u.",
      `if`(abs(11.12*Eh_eV*a0^6 - 6.64) < 0.01, 0, 1)):
NOTE("Table 3 of the article compares C_vdw (eV A^6, from the SAPT fits) with Olney's C6 (a.u.): mixed units."):

SUMMARY():
