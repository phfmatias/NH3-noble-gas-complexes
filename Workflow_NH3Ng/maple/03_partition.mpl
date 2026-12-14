# =====================================================================
#  03_partition.mpl   (Workflow_NH3Ng)
#
#  The rovibrational partition function of the complex (eq. 18 of the article).
#  1. q_rot = sum (2J+1) exp(-x J(J+1)): Mulholland series (Euler-
#     Maclaurin), coefficients 1/3, 1/15, 4/315, 1/315 (the CO spreadsheet, Baggio 2017, uses 1/60).
#  2. The sum WITHOUT the factor (2J+1), as printed in the article.
#  3. Sum truncated at Jmax (the rotation of a shallow well comes to an end).
#  4. Thermodynamics from ln q: U, Cv, S by Boltzmann averages.
#  Pure ASCII.
# =====================================================================
interface(prettyprint = 0, warnlevel = 0):
read "maple/00_checker.mpl":
HEADING("03 - ROVIBRATIONAL PARTITION FUNCTION: MULHOLLAND, (2J+1), TRUNCATION"):

# ---------------------------------------------------------------------
SECTION("1. Euler-Maclaurin for q_rot(x) = sum_{J>=0} (2J+1) exp(-x J(J+1))"):
assume(x > 0):
f := J -> (2*J + 1)*exp(-x*J*(J + 1)):
I0 := int(f(J), J = 0 .. infinity):
CHECK("integral: int_0^inf (2J+1) e^{-x J(J+1)} dJ = 1/x", simplify(I0 - 1/x)):
# Euler-Maclaurin: sum_{J>=0} f(J) = int + f(0)/2 - sum_k B_{2k}/(2k)! f^{(2k-1)}(0)
EM := I0 + f(0)/2 - add(bernoulli(2*k)/(2*k)!*eval(diff(f(J), J $ (2*k - 1)), J = 0), k = 1 .. 5):
serEM := series(EM, x = 0, 5):
printf("      Euler-Maclaurin: q_rot = %a\n", convert(serEM, polynom)):
Mul := 1/x + 1/3 + x/15 + 4*x^2/315 + x^3/315:
CHECK("q_rot = 1/x + 1/3 + x/15 + 4 x^2/315 + x^3/315 + O(x^4) (Mulholland)",
      simplify(convert(series(EM - Mul, x = 0, 4), polynom))):
sheet := 1/x + 1/3 + x/15 + x^2/60 - x^3/720:
CHECK_ERRATUM("the series of the CO spreadsheet (1/60 and -1/720) is NOT Mulholland's",
      simplify(convert(series(EM - sheet, x = 0, 4), polynom))):
# numerical cross-check: exact sum against the series
Digits := 30:
for xv in [0.01, 0.1, 0.5] do
  qex := evalf(add(f(J), J = 0 .. 4000), 30):
  qex := eval(qex, x = xv):
  printf("      x = %.2f: direct sum = %.15f ; Mulholland (4 terms + x^3) = %.15f ; spreadsheet = %.15f\n",
         xv, qex, evalf(eval(Mul, x = xv)), evalf(eval(sheet, x = xv))):
end do:
qd := x0 -> evalf(add(eval(f(J), x = x0), J = 0 .. 3000)):
resM := x0 -> (qd(x0) - evalf(eval(Mul, x = x0)))/(4*x0^4/3465):
printf("      (sum - Mulholland)/(4 x^4/3465) = %.4f (x = 0.1) ; %.4f (x = 0.05) ; %.4f (x = 0.02)\n",
       resM(0.1), resM(0.05), resM(0.02)):
CHECK("what remains of the sum after Mulholland is the next term, 4 x^4/3465: the ratio tends to 1 (to 2 percent at x = 0.02)",
      `if`(abs(resM(0.02) - 1) < 0.02 and abs(resM(0.02) - 1) < abs(resM(0.1) - 1), 0, 1)):
NOTE("For NH3-Ar at 100 K, x = c2 B/T = 1.4388*0.09/100 ~ 1.3e-3: the two series agree; that is not the problem."):

# ---------------------------------------------------------------------
SECTION("2. The sum WITHOUT (2J+1), as printed in eq. 18 of the article"):
g := J -> exp(-x*J*(J + 1)):
Ig := simplify(int(g(J), J = 0 .. infinity)):
printf("      int_0^inf e^{-x J(J+1)} dJ = %a\n", simplify(Ig)):
CHECK("without (2J+1): the leading term is (1/2) sqrt(pi/x) (and not 1/x)",
      simplify(limit(Ig*sqrt(x), x = 0, right) - sqrt(Pi)/2)):
rat := evalf(eval(1/x/((1/2)*sqrt(Pi/x)), x = 1.4388*0.0906/100)):
printf("      NH3-Ar at 100 K (x = %.3e): ratio (with 2J+1)/(without 2J+1) = %.1f, i.e. RT ln = %.2f kJ/mol\n",
       evalf(1.4388*0.0906/100), rat, evalf(8.314462618*100*ln(rat)/1000)):
CHECK("omitting the (2J+1) changes q by a factor > 20 for NH3-Ar at 100 K", `if`(rat > 20, 0, 1)):
NOTE("There is no way to tell from Figure 9 whether the student's code omitted the (2J+1); script 14 tests both hypotheses."):

# ---------------------------------------------------------------------
SECTION("3. Truncated sum: sum_{J=0}^{Jm} (2J+1) e^{-x J(J+1)}  and the error of the limit Jm -> infinity"):
It := int(f(J), J = 0 .. Jm + 1):
CHECK("int_0^{Jm+1} (2J+1) e^{-x J(J+1)} dJ = [1 - e^{-x (Jm+1)(Jm+2)}]/x", simplify(It - (1 - exp(-x*(Jm + 1)*(Jm + 2)))/x)):
NOTE("The fraction of the infinite sum above the cutoff is exp(-x (Jm+1)(Jm+2)) = exp(-E_rot(Jm+1)/kT): it is only negligible"):
NOTE("when the rotational energy of the first J without a bound state (of the order of De) is large compared to kT."):
# rough estimate: E_rot(Jm+1) between |E00| = 87.8 cm^-1 and De = 106.3 cm^-1 (NH3-Ar)
fr1 := evalf(exp(-106.3/(0.695034800*100))): fr2 := evalf(exp(-87.8/(0.695034800*100))):
printf("      NH3-Ar, T = 100 K: E_rot(Jm+1) between |E00| = 87.8 and De = 106.3 cm^-1 -> fraction above the cutoff: %.2f to %.2f\n", fr1, fr2):
CHECK("NH3-Ar at 100 K: more than 15 percent of the infinite sum over J comes from J without a bound state", `if`(fr1 > 0.15, 0, 1)):

# ---------------------------------------------------------------------
SECTION("4. Thermodynamics from ln q: U = <E>, Cv = var(E)/kT^2, S = k ln q + U/T"):
# q(beta) = sum_i g_i e^{-beta E_i}: checks the identities with 3 generic levels
qb := add(gg[i]*exp(-bb*EE[i]), i = 1 .. 3):
Um := add(gg[i]*EE[i]*exp(-bb*EE[i]), i = 1 .. 3)/qb:
E2m := add(gg[i]*EE[i]^2*exp(-bb*EE[i]), i = 1 .. 3)/qb:
CHECK("-d ln q/d beta = <E>", simplify(-diff(ln(qb), bb) - Um)):
CHECK("d^2 ln q/d beta^2 = <E^2> - <E>^2", simplify(diff(ln(qb), bb, bb) - (E2m - Um^2))):
# in T: beta = 1/(k T): U = k T^2 d ln q/dT; Cv = dU/dT = k beta^2 var(E)
Ut := eval(Um, bb = 1/(k*T)):
CHECK("Cv = dU/dT = var(E)/(k T^2)", simplify(diff(Ut, T) - eval(E2m - Um^2, bb = 1/(k*T))/(k*T^2))):
St := k*ln(eval(qb, bb = 1/(k*T))) + Ut/T:
CHECK("S = k ln q + U/T satisfies dS/dT = Cv/T", simplify(diff(St, T) - diff(Ut, T)/T)):
NOTE("DVRKing (dvr.thermo and complexation.partition) uses exactly these moments, with no finite difference in T."):

SUMMARY():
