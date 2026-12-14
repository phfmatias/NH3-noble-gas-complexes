# =====================================================================
#  02_nuclear_constants.mpl   (Workflow_NH3Ng)
#
#  1. The nuclear radial equation (eq. 15 of the article has dF/dR).
#  2. Be in cm^-1.
#  3. The inversion of the levels into spectroscopic constants (eq. 16 of
#     the article): the six formulas (five constants and Be) derived from
#     scratch; the one for alfa_e has a flipped sign in the article.
#  4. Application to the levels of the student's LEVEL runs (Ar, Kr):
#     reproduces Table 4 of the article; propagation of the 1e-4 cm^-1 rounding.
#  Pure ASCII.
# =====================================================================
interface(prettyprint = 0, warnlevel = 0):
read "maple/00_checker.mpl":
HEADING("02 - NUCLEAR EQUATION AND SPECTROSCOPIC CONSTANTS FROM THE LEVELS"):

# ---------------------------------------------------------------------
SECTION("1. Radial equation: psi = F(R)/R Y_JM  =>  -hb^2/(2mu) F'' + [V + hb^2 J(J+1)/(2mu R^2)] F = E F"):
lapR := (1/R^2)*diff(R^2*diff(F(R)/R, R), R):
CHECK("radial part of the Laplacian of F/R: (1/R^2) d/dR (R^2 d/dR (F/R)) = F''/R", simplify(lapR - diff(F(R), R, R)/R)):
# the angular part: L^2 Y = J(J+1) Y, tested with an explicit spherical harmonic (J = 2, M = 0)
Y20 := 3*cos(th)^2 - 1:
angY := (1/sin(th))*diff(sin(th)*diff(Y20, th), th):
CHECK("angular part: (1/sin) d/dth (sin dY/dth) = -J(J+1) Y for Y_20 (J = 2)", simplify(angY + 6*Y20)):
H3 := -hb^2/(2*mu)*(lapR*Y20 + (F(R)/R)*angY/R^2) + V(R)*F(R)/R*Y20:
Hrad := (-hb^2/(2*mu)*diff(F(R), R, R) + (V(R) + hb^2*2*3/(2*mu*R^2))*F(R))/R*Y20:
CHECK("H (F/R) Y = [(-hb^2/2mu F'' + (V + hb^2 J(J+1)/(2mu R^2)) F)/R] Y  (J = 2)", simplify(H3 - Hrad)):
Hpap := (-hb^2/(2*mu)*diff(F(R), R) + (V(R) + hb^2*6/(2*mu*R^2))*F(R))/R*Y20:
CHECK_ERRATUM("eq. 15 of the article, with dF/dR instead of d2F/dR2, is NOT the radial equation", simplify(H3 - Hpap)):

# ---------------------------------------------------------------------
SECTION("2. Rotational constant: Be = hb^2/(2 mu Re^2) = h/(8 pi^2 c mu Re^2) in cm^-1"):
CHECK("hb^2/(2 mu Re^2)/(h c) = h/(8 pi^2 c mu Re^2)  (hb = h/(2 pi))",
      simplify(eval((hb^2/(2*mu*Re^2))/(h*c), hb = h/(2*Pi)) - h/(8*Pi^2*c*mu*Re^2))):
NOTE("The article writes Be = h N_A/(8 pi^2 c mu Re^2): correct if mu is a MOLAR mass (kg/mol), since mu_molecule = mu/N_A."):
Digits := 16:
hh := 6.62607015e-34: cc := 2.99792458e10: uu := 1.66053906660e-27:
HB2 := evalf((hh/(2*Pi))^2/(2*uu*1e-20)/(hh*cc)):
printf("      hbar^2/(2 u A^2) = %.12f cm^-1  (Be = %.6f/(mu[u] Re[A]^2))\n", HB2, HB2):
CHECK("hbar^2/(2 u A^2) = 16.857629 cm^-1 (the usual 16.8576)", `if`(abs(HB2 - 16.857629) < 1e-6, 0, 1)):

# ---------------------------------------------------------------------
SECTION("3. Inversion: E(v,J) = we u - wexe u^2 + weye u^3 + [Be - ae u + ge u^2] J(J+1),  u = v + 1/2"):
Edun := (v, J) -> we*(v + 1/2) - wexe*(v + 1/2)^2 + weye*(v + 1/2)^3
                  + (Be - ae*(v + 1/2) + ge*(v + 1/2)^2)*J*(J + 1):
# data: differences at J = 0 (d_v = E(v,0) - E(0,0)) and at J = 1 (D_v = E(v,1) - E(0,1))
eqs := {Edun(1,0) - Edun(0,0) = d1, Edun(2,0) - Edun(0,0) = d2, Edun(3,0) - Edun(0,0) = d3,
        Edun(1,1) - Edun(0,1) = D1, Edun(2,1) - Edun(0,1) = D2}:
sol := solve(eqs, {we, wexe, weye, ae, ge}):
for q in [we, wexe, weye, ae, ge] do printf("      %a = %a\n", q, collect(eval(q, sol), [d1, d2, d3, D1, D2])) end do:
# the formulas of the article (eq. 16), with the vibrational constants already obtained
Wy := (3*d1 - 3*d2 + d3)/6:
Wx := (13*d1 - 11*d2 + 3*d3)/4:
W  := (141*d1 - 93*d2 + 23*d3)/24:
CHECK("weye = [3 d1 - 3 d2 + d3]/6   (article: 'omega_e gamma_e', it is omega_e y_e)", simplify(eval(weye, sol) - Wy)):
CHECK("wexe = [13 d1 - 11 d2 + 3 d3]/4", simplify(eval(wexe, sol) - Wx)):
CHECK("we = [141 d1 - 93 d2 + 23 d3]/24", simplify(eval(we, sol) - W)):
aeC := (-12*D1 + 4*D2 + 4*W - 23*Wy)/8:
aeP := (-12*D1 - 4*D2 + 4*W - 23*Wy)/8:
geP := (-2*D1 + D2 + 2*Wx - 9*Wy)/4:
CHECK("alfa_e = [-12 D1 + 4 D2 + 4 we - 23 weye]/8   (sign + on D2)", simplify(eval(ae, sol) - aeC)):
CHECK_ERRATUM("the article's formula for alfa_e, with -4(eps21 - eps01), is NOT the solution", simplify(eval(ae, sol) - aeP)):
CHECK("gama_e = [-2 D1 + D2 + 2 wexe - 9 weye]/4   (same as the article)", simplify(eval(ge, sol) - geP)):
BeS := (Edun(0,1) - Edun(0,0))/2 + ae/2 - ge/4:
CHECK("Be = [E(0,1) - E(0,0)]/2 + alfa_e/2 - gama_e/4", simplify(BeS - Be)):
# eq. 17 of the article: E(v,J) = E(v,0) + Be J(J+1) + alfa_e (v+1/2) J(J+1), without gama_e. For the test
# to discriminate only the sign, it is compared with the model of eq. 16 also without gama_e (ge = 0).
Epap := (v, J) -> Edun(v,0) + Be*J*(J+1) + ae*(v + 1/2)*J*(J+1):
EpapC := (v, J) -> Edun(v,0) + Be*J*(J+1) - ae*(v + 1/2)*J*(J+1):
CHECK_ERRATUM("eq. 17 of the article: with + alfa_e (v+1/2) J(J+1) the spacing D1 - d1 differs from that of eq. 16 (ge = 0)",
      eval(simplify(Epap(1,1) - Epap(0,1) - (Edun(1,1) - Edun(0,1))), ge = 0)):
CHECK("positive control: with - alfa_e (v+1/2) J(J+1) eq. 17 agrees with eq. 16 (ge = 0)",
      eval(simplify(EpapC(1,1) - EpapC(0,1) - (Edun(1,1) - Edun(0,1))), ge = 0)):
# non-vacuity control: Morse (weye = 0 exactly) at J = 0
EM := v -> wM*(v + 1/2) - xM*(v + 1/2)^2:
subM := [d1 = EM(1)-EM(0), d2 = EM(2)-EM(0), d3 = EM(3)-EM(0)]:
CHECK_VEC("with Morse levels (J = 0) the formulas return exact we, wexe and weye = 0",
      [eval(W, subM) - wM, eval(Wx, subM) - xM, eval(Wy, subM)]):
# the model has no centrifugal distortion; if the levels have it, -(Dc + bc (v+1/2)) J^2 (J+1)^2,
# the same formulas return shifted constants:
EdC := (v, J) -> Edun(v, J) - (Dc + bc*(v + 1/2))*J^2*(J + 1)^2:
subC := [d1 = EdC(1,0)-EdC(0,0), d2 = EdC(2,0)-EdC(0,0), d3 = EdC(3,0)-EdC(0,0), D1 = EdC(1,1)-EdC(0,1), D2 = EdC(2,1)-EdC(0,1)]:
aeD := eval(aeC, subC): geD := eval(geP, subC):
CHECK_VEC("with centrifugal distortion in the levels: alfa_e -> alfa_e + 2 bc, gama_e exact, Be -> Be - 2 Dc",
      [aeD - (ae + 2*bc), geD - ge, (EdC(0,1) - EdC(0,0))/2 + aeD/2 - geD/4 - (Be - 2*Dc)]):
NOTE("With D ~ 4 Be^3/we^2 ~ 2e-6 cm^-1 (Ar), the deviation of Be and of alfa_e stays below the rounding bound."):

# ---------------------------------------------------------------------
SECTION("4. Application to the levels of the student's LEVEL runs (fort.7, 4 decimals): Table 4 of the article"):
Digits := 20:
levels := table():
levels["Ar"] := [[-87.8202, -56.7090, -33.1499, -16.7096], [-87.6391, -56.5450, -33.0055]]:
levels["Kr"] := [[-115.2243, -82.8432, -56.3558, -35.5854], [-115.0787, -82.7081, -56.2322]]:
tab4 := table():
tab4["Ar"] := [0.0722, 4.101, 39.0785, 0.0073, -0.0006]:
tab4["Kr"] := [0.0295, 3.0794, 38.4441, 0.0046, -0.0003]:
for g in ["Ar", "Kr"] do
  E0 := levels[g][1]: E1 := levels[g][2]:
  sub := [d1 = E0[2]-E0[1], d2 = E0[3]-E0[1], d3 = E0[4]-E0[1], D1 = E1[2]-E1[1], D2 = E1[3]-E1[1]]:
  vals := evalf(eval([Wy, Wx, W, aeC, geP], sub)):
  aP := evalf(eval(aeP, sub)):
  Bv := evalf((E1[1] - E0[1])/2 + vals[4]/2 - vals[5]/4):
  printf("      %s: weye = %.5f  wexe = %.5f  we = %.5f  alfa_e = %.5f  gama_e = %.5f  Be = %.5f\n",
         g, vals[1], vals[2], vals[3], vals[4], vals[5], Bv):
  printf("      %s: with the printed formula for alfa_e: %.4f (the article lists %.4f)\n", g, aP, tab4[g][4]):
  # tolerance: the rounding bound of section 5 (levels with 4 decimals) + half a unit of the last printed decimal
  tolT := [6.67e-5 + 5e-5, 4.0e-4 + 5e-4, 6.83e-4 + 5e-5, 3.0e-4 + 5e-5, 1.0e-4 + 5e-5]:
  printf("      %s: |ours - Table 4| = %.1e %.1e %.1e %.1e %.1e\n", g, seq(abs(vals[i] - tab4[g][i]), i = 1 .. 5)):
  CHECK(cat(g, ": the 5 constants (correct formulas) reproduce Table 4 within the rounding bound"),
        `if`(max(seq(abs(vals[i] - tab4[g][i]) - tolT[i], i = 1 .. 5)) <= 0, 0, 1)):
  CHECK(cat(g, ": the printed formula for alfa_e would give an absurd value (|alfa_e| > 1 cm^-1): the error is only a typo"),
        `if`(abs(aP) > 1, 0, 1)):
  printf("      %s: wexe/we = %.4f %%\n", g, 100*vals[2]/vals[3]):
end do:
CHECK("wexe/we = 10.49 percent (Ar) and 8.01 (Kr), as in the text of the article",
      `if`(abs(100*4.1010/39.0785 - 10.494) < 0.01 and abs(100*3.0794/38.4441 - 8.010) < 0.01, 0, 1)):

# ---------------------------------------------------------------------
SECTION("5. How much the rounding of the levels (4 decimals, |error| <= 5e-5 cm^-1) weighs on each constant"):
Evars := [E00, E10, E20, E30, E01, E11, E21]:
subE := [d1 = E10 - E00, d2 = E20 - E00, d3 = E30 - E00, D1 = E11 - E01, D2 = E21 - E01]:
cnames := ["weye", "wexe", "we", "alfa_e", "gama_e"]:
fs := [Wy, Wx, W, aeC, geP]:
for i to 5 do
  lin := expand(eval(fs[i], subE)):
  cf := [seq(coeff(lin, Evars[j]), j = 1 .. 7)]:
  bound := add(abs(cf[j]), j = 1 .. 7)*5e-5:
  printf("      %-7s = %a ;  sum |coef| = %a ;  error bound = %.2e cm^-1\n", cnames[i], cf, add(abs(cf[j]), j = 1 .. 7), bound):
end do:
lin := expand(eval(aeC, subE)):
boundA := add(abs(coeff(lin, Evars[j])), j = 1 .. 7)*5e-5:
CHECK("the error bound of alfa_e (4 decimals in the levels) is larger than 3 percent of Ar's own alfa_e (0.0073)",
      `if`(boundA > 0.03*0.0073, 0, 1)):
boundG := add(abs(coeff(expand(eval(geP, subE)), Evars[j])), j = 1 .. 7)*5e-5:
printf("      gama_e bound / |gama_e|: Ar %.2f ; Kr %.2f\n", boundG/0.000625, boundG/0.000250):
NOTE("gama_e has at most one significant digit for Ar and none reliable for Kr. Script 13 redoes"):
NOTE("everything with the DVR levels at full precision and compares with a Dunham fit to all levels."):

SUMMARY():
