# =====================================================================
#  05_virial.mpl   (Workflow_NH3Ng)
#
#  The cross second virial coefficient B12(T) (section 2.3 of the article).
#  1. Mayer: hard sphere and square well (sanity checks).
#  2. The four regions of the article: core, Gauss, C6 tail (exact series).
#  3. Gauss-Legendre: correct mapping; the printed formula (x_i^2) and the
#     number of terms; Monte Carlo with n-1 terms.
#  4. Wigner-Kirkwood hbar^2: the diagonal density from the Mehler kernel,
#     the integration by parts in 3D and the final prefactor for the pair (mu).
#  5. Born phase of the tail -C6/R^6 (used in DVRKing for high l).
#  6. Beth-Uhlenbeck integrated by parts (Levinson) and B_bound = -N_A K_c/2.
#  7. Anisotropy: Jensen's inequality (the Mayer average over the
#     sites makes B more negative than the Mayer of the mean potential).
#  Pure ASCII.
# =====================================================================
interface(prettyprint = 0, warnlevel = 0):
read "maple/00_checker.mpl":
HEADING("05 - SECOND VIRIAL COEFFICIENT: CLASSICAL, QUADRATURES, WIGNER-KIRKWOOD, QUANTUM"):

# ---------------------------------------------------------------------
SECTION("1. Mayer: B = -2 pi N_A int_0^inf (e^{-V/kT} - 1) R^2 dR (per molecule: N_A = 1)"):
Bmay := V -> -2*Pi*int((exp(-V/kT) - 1)*R^2, R = 0 .. infinity):
Bhs := -2*Pi*(int((0 - 1)*R^2, R = 0 .. sig)):
CHECK("hard sphere of diameter sig: B = (2/3) pi sig^3", simplify(Bhs - 2*Pi*sig^3/3)):
Bsw := -2*Pi*(int(-R^2, R = 0 .. sig) + int((exp(eps/kT) - 1)*R^2, R = sig .. lam*sig)):
CHECK("square well (depth eps, range lam sig): B = (2/3) pi sig^3 [1 - (lam^3 - 1)(e^{eps/kT} - 1)]",
      simplify(Bsw - 2*Pi*sig^3/3*(1 - (lam^3 - 1)*(exp(eps/kT) - 1)))):

# ---------------------------------------------------------------------
SECTION("2. The regions of the article: B1 (core) + B2 + B3 (Gauss) + B4 (tail)"):
NOTE("B1 = -2 pi int_0^R1 (0 - 1) R^2 dR = (2/3) pi R1^3 only if e^{-V/kT} = 0 on [0, R1]: R1 has to be on the wall."):
# tail with V = -C6/R^6: exact series term by term
assume(Rt > 0):
tn := n -> int((C6/(kT*R^6))^n/n!*R^2, R = Rt .. infinity):
CHECK("int_Rt^inf (C6/kT)^n/n! R^(2-6n) dR = (C6/kT)^n/n! Rt^(3-6n)/(6n-3), n = 1..4",
      simplify(add(tn(n) - (C6/kT)^n/n!*Rt^(3 - 6*n)/(6*n - 3), n = 1 .. 4))):
B4art := 2*Pi/kT*int(-C6/R^6*R^2, R = Rt .. infinity):
CHECK("B4 of the article (1st order, e^{-V/kT} ~ 1 - V/kT) = -2 pi C6/(3 kT Rt^3)", simplify(B4art + 2*Pi*C6/(3*kT*Rt^3))):
NOTE("The first neglected term is -2 pi (C6/kT)^2/(18 Rt^9): DVRKing sums the whole series (40 terms)."):

# ---------------------------------------------------------------------
SECTION("3. Gauss-Legendre on [a, b] and Monte Carlo"):
Digits := 30:
x6 := [fsolve(orthopoly[P](6, t), t)]:
w6 := [seq(2/((1 - xi^2)*eval(diff(orthopoly[P](6, t), t), t = xi)^2), xi in x6)]:
CHECK("6 Gauss-Legendre nodes: sum of the weights = 2", `if`(abs(add(w6[i], i = 1 .. 6) - 2) < 1e-25, 0, 1)):
GL := (f, aa, bb) -> (bb - aa)/2*add(w6[i]*f((aa + bb)/2 + (bb - aa)/2*x6[i]), i = 1 .. 6):
CHECK("with R(x) = (a+b)/2 + (b-a)/2 x, the 6-node rule is exact for degree 11 (int_2^5 R^11 dR)",
      `if`(abs(GL(r -> r^11, 2, 5) - int(r^11, r = 2 .. 5))/int(r^11, r = 2 .. 5) < 1e-25, 0, 1)):
CHECK_CTRL("control: degree 12 is no longer exact (the error of the 6-node rule shows up)",
      `if`(abs(GL(r -> r^12, 2, 5) - int(r^12, r = 2 .. 5))/int(r^12, r = 2 .. 5) < 1e-25, 0, 1)):
Digits := 10:
# the printed formula: (R2 - R1)/2 sum w_i (...) x_i^2, with the node x_i in [-1,1] instead of R(x_i)
imp := (bb - aa)/2*add(w6[i]*x6[i]^2, i = 1 .. 6):
CHECK_ERRATUM("eqs. 22-23 of the article: with x_i^2 (unmapped node) instead of R(x_i)^2 the rule does NOT integrate R^2 on [a,b]",
      simplify(eval(imp - int(r^2, r = aa .. bb), [aa = 3, bb = 5]))):
NOTE("The printed sum runs from i = 0 to 6: seven terms for a 'six-point' rule (and from 0 to 10 for the ten-point one)."):
# Monte Carlo: E[(b-a)/n sum_{i=1}^{n-1} f(X_i)] = (n-1)/n I
# the expected value of f(X), X uniform on [a,b], with density 1/(b-a); f = R^2 e^{-R} as an example
fmc := r -> r^2*exp(-r):
EfX := int(fmc(r)/(bb - aa), r = aa .. bb):
CHECK("MC with the sum from i = 1 to n-1 (eq. 24): E[(b-a)/n sum_{i=1}^{n-1} f(X_i)] = (n-1)/n int_a^b f (bias of -1/n)",
      simplify((bb - aa)/nn*(nn - 1)*EfX - (nn - 1)/nn*int(fmc(r), r = aa .. bb))):
# and by simulation (fixed seed): f = R^2 on [0,1], n = 4; M = 20000 repetitions of the estimator
rr := rand(0 .. 10^12): randomize(20260925):
Mrep := 20000: acc := 0.: acc2 := 0.:
for jj to Mrep do
  est := add(evalf(rr()/10^12)^2, ii = 1 .. 3)/4:
  acc := acc + est: acc2 := acc2 + est^2:
end do:
avg := acc/Mrep: se := sqrt((acc2/Mrep - avg^2)/Mrep):
printf("      simulation, f = R^2 on [0,1], n = 4, sum from 1 to 3, %d repetitions: mean = %.5f +- %.5f ; (n-1)/n I = 0.25000 ; I = 0.33333\n", Mrep, avg, se):
CHECK("the simulation gives (n-1)/n I (within 4 standard errors) and departs from I (by more than 20 standard errors)",
      `if`(abs(avg - 0.25) < 4*se and abs(avg - 1/3) > 20*se, 0, 1)):
NOTE("The correct estimator is (b-a)/n sum_{i=1}^{n} f(X_i), unbiased, with standard error (b-a) sd(f)/sqrt(n)."):

# ---------------------------------------------------------------------
SECTION("4. Wigner-Kirkwood hbar^2: diagonal density of the oscillator (Mehler) expanded in hbar"):
# 1D: rho(x,x) = sqrt(m w/(2 pi hb sinh(b hb w))) exp(-(m w/hb) tanh(b hb w/2) x^2), V = m w^2 x^2/2
rho := sqrt(m*w/(2*Pi*hb*sinh(b*hb*w)))*exp(-(m*w/hb)*tanh(b*hb*w/2)*x^2):
rhocl := sqrt(m/(2*Pi*b*hb^2))*exp(-b*m*w^2*x^2/2):
Vh := m*w^2*x^2/2:
rat := series(simplify(rho/rhocl), hb = 0, 4):
WK1 := 1 - b^2*hb^2/(12*m)*diff(Vh, x, x) + b^3*hb^2/(24*m)*diff(Vh, x)^2:
CHECK("rho/rho_cl = 1 - (b^2 hb^2/12m) V'' + (b^3 hb^2/24m) V'^2 + O(hb^4)  [Mehler, exact]",
      simplify(convert(rat, polynom) - WK1)):
CHECK_CTRL("control: with 1/24 in the V'' term the expansion does not agree", simplify(convert(rat, polynom) - (WK1 + b^2*hb^2/(24*m)*diff(Vh, x, x)))):
NOTE("In 3D the kernel is a product of three 1D ones (anisotropic oscillator): V'' -> Laplacian, V'^2 -> |grad V|^2."):
# radial integration by parts: int e^{-bV} lap(V) r^2 dr = b int e^{-bV} V'^2 r^2 dr (+ boundary term)
ide := diff(exp(-b*U(r))*r^2*diff(U(r), r), r) - (exp(-b*U(r))*(diff(U(r), r, r) + 2/r*diff(U(r), r))*r^2
       - b*exp(-b*U(r))*diff(U(r), r)^2*r^2):
CHECK("d/dr[e^{-bU} r^2 U'] = e^{-bU} r^2 lap(U) - b e^{-bU} U'^2 r^2 (identity: the boundary term vanishes at 0 and at inf)", simplify(ide)):
# assembly: B = -(1/2) int (W - 1) d^3r, W = e^{-bV}[1 - (b^2 hb^2/12 mu) lap V + (b^3 hb^2/24 mu) V'^2]
corr := -(1/2)*4*Pi*(-(b^2*hb^2/(12*mu))*(b*J2) + (b^3*hb^2/(24*mu))*J2):
CHECK("B1 = +(pi hb^2 b^3/(12 mu)) int e^{-bV} V'^2 R^2 dR  (J2 = that integral; per molecule)",
      simplify(corr - Pi*hb^2*b^3/(12*mu)*J2)):
NOTE("For identical pairs of mass m, mu = m/2: B1 = pi hb^2 b^3/(6m) J2 = h^2/(24 pi m (kT)^3) J2 (Hirschfelder-Curtiss-Bird)."):
CHECK("h^2/(24 pi m) = pi hb^2/(6 m) with hb = h/(2 pi)", simplify(eval(Pi*hb^2/(6*m), hb = h/(2*Pi)) - h^2/(24*Pi*m))):
# numerical cross-check of the integration-by-parts identity for an LJ (eps = 1, sig = 1, b = 1)
Digits := 25:
Vlj := 4*(r^(-12) - r^(-6)):
lhs1 := evalf(Int(exp(-Vlj)*(diff(Vlj, r, r) + 2/r*diff(Vlj, r))*r^2, r = 0.5 .. 12, digits = 20)):
rhs1 := evalf(Int(exp(-Vlj)*diff(Vlj, r)^2*r^2, r = 0.5 .. 12, digits = 20)):
bdry := evalf(eval(exp(-Vlj)*r^2*diff(Vlj, r), r = 12) - eval(exp(-Vlj)*r^2*diff(Vlj, r), r = 0.5)):
printf("      LJ, kT = eps, [0.5; 12]: int e^{-bV} lap V r^2 = %.12f ; b int e^{-bV} V'^2 r^2 = %.12f ; boundary = %.12f\n", lhs1, rhs1, bdry):
CHECK("integration-by-parts identity, numerical (LJ): left-hand side = boundary + right-hand side (< 1e-12)",
      `if`(abs(lhs1 - rhs1 - bdry) < 1e-12, 0, 1)):
Digits := 10:
NOTE("The boundary term at R = 12 (r^2 V' ~ 6 C6/R^5) vanishes when the upper limit goes to infinity: the identity is exact."):
# the hbar^4 term (Kihara/HCB) checked on the isotropic 3D oscillator, where the partition function is exact:
# int rho(r,r) d^3r / int e^{-bV} d^3r = [u/(2 sinh(u/2))]^3, u = b hb w
serZ := series((u/(2*sinh(u/2)))^3, u = 0, 6):
CHECK("[u/(2 sinh(u/2))]^3 = 1 - u^2/8 + 17 u^4/1920 + O(u^6)",
      simplify(convert(serZ, polynom) - (1 - u^2/8 + 17*u^4/1920))):
Vo := mu*w^2*r^2/2:
Zcl := int(4*Pi*r^2*exp(-b*Vo), r = 0 .. infinity) assuming b > 0, mu > 0, w > 0:
Bex := -(1/2)*Zcl*(-(b*hb*w)^2/8 + 17*(b*hb*w)^4/1920):
B1o := Pi*hb^2*b^3/(12*mu)*int(exp(-b*Vo)*diff(Vo, r)^2*r^2, r = 0 .. infinity) assuming b > 0, mu > 0, w > 0:
brk := diff(Vo, r, r)^2 + 2*diff(Vo, r)^2/r^2 + 10*b*diff(Vo, r)^3/(9*r) - 5*b^2*diff(Vo, r)^4/36:
B2o := -Pi*hb^4*b^4/(240*mu^2)*int(exp(-b*Vo)*brk*r^2, r = 0 .. infinity) assuming b > 0, mu > 0, w > 0:
CHECK("3D oscillator: B(1) = (pi hb^2 b^3/12 mu) int e^{-bV} V'^2 R^2 dR reproduces the u^2 term of the exact partition function",
      simplify(B1o - coeff(expand(Bex), hb, 2)*hb^2) assuming b > 0, mu > 0, w > 0):
CHECK("3D oscillator: B(2) = -(pi hb^4 b^4/240 mu^2) int e^{-bV}[V''^2 + 2V'^2/R^2 + 10bV'^3/9R - 5b^2V'^4/36] R^2 dR reproduces the u^4 term",
      simplify(B2o - coeff(expand(Bex), hb, 4)*hb^4) assuming b > 0, mu > 0, w > 0):
CHECK_CTRL("control: with 1/120 instead of 1/240 the u^4 term does not agree",
      simplify(2*B2o - coeff(expand(Bex), hb, 4)*hb^4) assuming b > 0, mu > 0, w > 0):
NOTE("In DVRKing the same term is checked against the exact quantum B of a light LJ (output/18_dvrking_tests.txt)."):

# ---------------------------------------------------------------------
SECTION("5. Born phase of V = -C6/R^6: delta_l = (C6 k^4/K) int_0^inf j_l(x)^2 x^-4 dx"):
for l from 2 to 7 do
  jl := sqrt(Pi/(2*xx))*BesselJ(l + 1/2, xx):
  In := int(jl^2*xx^(-4), xx = 0 .. infinity):
  fo := 3*Pi/((2*l + 5)*(2*l + 3)*(2*l + 1)*(2*l - 1)*(2*l - 3)):
  CHECK(sprintf("l = %d: int j_l^2 x^-4 dx = 3 pi/[(2l+5)(2l+3)(2l+1)(2l-1)(2l-3)] = %a", l, fo), simplify(In - fo)):
end do:
NOTE("(For l <= 1 the integral diverges at x -> 0: the Born approximation of the tail only holds for high l.)"):

# ---------------------------------------------------------------------
SECTION("6. Beth-Uhlenbeck (distinguishable) integrated by parts and the bound part"):
# (1/pi) int_0^inf delta'(k) e^{-a k^2} dk = -delta(0)/pi + (2a/pi) int k delta e^{-a k^2} dk
dmod := n0*Pi*exp(-k^2) + c1*k*exp(-2*k^2):
lhs2 := (1/Pi)*int(diff(dmod, k)*exp(-a*k^2), k = 0 .. infinity) assuming a > 0:
rhs2 := -eval(dmod, k = 0)/Pi + (2*a/Pi)*int(k*dmod*exp(-a*k^2), k = 0 .. infinity) assuming a > 0:
CHECK("integration by parts with delta(inf) = 0 (model delta with delta(0) = n0 pi)", simplify(lhs2 - rhs2)):
NOTE("The boundary term is -delta_l(0)/pi = -n_l by Levinson's theorem (cited, not tested here; DVRKing checks it"):
NOTE("numerically, output/15_virial.txt): it replaces sum (2l+1) e^{-bE} by sum (2l+1)(e^{-bE} - 1)."):
NOTE("B12 = -(N_A/2) Lam^3 [sum_b (2l+1)(e^{-bE_b} - 1) + (2a/pi) sum_l (2l+1) int k delta_l e^{-a k^2} dk],"):
NOTE("Lam^3 = (4 pi b K)^(3/2), a = b K. The bound part -(N_A/2) Lam^3 sum (2l+1) e^{-bE} = -(N_A/2) K_c (script 04)."):
CHECK("Lam_mu^3 = (h^2/(2 pi mu kT))^(3/2) = (4 pi b K)^(3/2) with K = hb^2/(2 mu), b = 1/kT",
      simplify(eval((h^2/(2*Pi*mu*kT))^(3/2) - (4*Pi*(1/kT)*hb^2/(2*mu))^(3/2), hb = h/(2*Pi))) assuming h > 0, mu > 0, kT > 0):
# B_bound = -K_c/2 from the species balance: p/kT = nA + nB + nAB, nAB = K_c nA nB, with nA + nAB = xA s and
# nB + nAB = xB s (s = total monomer density). The coefficient of s^2 in p/kT is 2 xA xB B12.
sq := [solve(nAB = Kc*(xA*s - nAB)*(xB*s - nAB), nAB)]:
sq := select(z -> simplify(eval(z, s = 0)) = 0, sq)[1]:
pkT := series(s - sq, s = 0, 3):
CHECK("p/kT = s - K_c xA xB s^2 + O(s^3): the complex contributes B12 = -K_c/2 (per molecule) to the cross virial",
      simplify(coeff(convert(pkT, polynom), s, 2) - 2*xA*xB*(-Kc/2))):

# ---------------------------------------------------------------------
SECTION("7. Anisotropy: <e^{-bV}>_sites >= e^{-b<V>} (Jensen) => B_aniso <= B(mean V)"):
Jen := (exp(-b*v1) + exp(-b*v2) + exp(-b*v3))/3 - exp(-b*(v1 + v2 + v3)/3):
# convexity: the minimum of Jen, for fixed v1+v2+v3, is at v1 = v2 = v3, where it equals 0
CHECK("Jensen: with v1 = v2 = v3 the difference is zero", simplify(eval(Jen, [v2 = v1, v3 = v1]))):
hs := VectorCalculus[Hessian](eval((exp(-b*v1) + exp(-b*v2) + exp(-b*v3))/3, b = 1), [v1, v2, v3]):
CHECK("the Hessian of (1/3) sum e^{-v_i} is diagonal with entries e^{-v_i}/3 > 0 (convex)", simplify(hs[1,1] - exp(-v1)/3) + abs(hs[1,2])):
jn := evalf(eval(Jen, [b = 1/10, v1 = -14.5, v2 = -12.6, v3 = -13.5])):
printf("      example (Ar, kT ~ 10 meV, V = -14.5; -12.6; -13.5 meV): <e^{-bV}> - e^{-b<V>} = %.4e > 0\n", jn):
CHECK("in the example the difference is positive: the anisotropic B is more negative", `if`(jn > 0, 0, 1)):
NOTE("The mean over the 3 sites as a quadrature over the sphere is an approximation (equal weights, 3 orientations): script 15"):
NOTE("measures the size of the effect with the curves of each site, not the exact anisotropy."):

SUMMARY():
