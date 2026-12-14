# =====================================================================
#  04_complexation.mpl   (Workflow_NH3Ng)
#
#  A + B <=> AB in an ideal gas, with the internal parts of A and B unchanged
#  (the pseudo-diatomic model of the article).
#  1. Center-of-mass / relative separation: Lambda_A^3 Lambda_B^3 / Lambda_AB^3 = Lambda_mu^3.
#  2. K_c = Lambda_mu^3 q ;  K = K_c p0/(kT) ;  dG0 = -RT ln K.
#  3. dH0 = N_A <E> - (5/2) RT ;  dS0 ;  dCp0.
#  4. Pressure: the dG of Figure 9 (all species at p) and the complexed fraction.
#  5. Classical limit: K_c -> 4 pi int r^2 e^{-bV} P(3/2, -bV) dr (bound states only).
#  Pure ASCII.
# =====================================================================
interface(prettyprint = 0, warnlevel = 0):
read "maple/00_checker.mpl":
HEADING("04 - COMPLEXATION THERMODYNAMICS A + B <=> AB (PSEUDO-DIATOMIC MODEL)"):

# ---------------------------------------------------------------------
SECTION("1. Translation: Lambda_A^3 Lambda_B^3 / Lambda_AB^3 = Lambda_mu^3, mu = mA mB/(mA + mB)"):
Lam := m -> h/sqrt(2*Pi*m*k*T):
CHECK("Lambda(mA)^3 Lambda(mB)^3 / Lambda(mA+mB)^3 = Lambda(mu)^3",
      simplify(Lam(mA)^3*Lam(mB)^3/Lam(mA + mB)^3 - Lam(mA*mB/(mA + mB))^3) assuming mA > 0, mB > 0, T > 0, k > 0, h > 0):
NOTE("q_trans = V/Lambda^3; in the ratio q_AB/(q_A q_B) the internal parts of A and B cancel (model assumption)"):
NOTE("and what remains is K_c = [AB]/([A][B]) = (V/Lambda_AB^3) q / ((V/Lambda_A^3)(V/Lambda_B^3)) * V = Lambda_mu^3 q."):

# ---------------------------------------------------------------------
SECTION("2. q with energies from the dissociation limit: q = sum g_i exp(-E_i/kT), E_i < 0"):
# dimensionless K (standard state p0): K = K_c * p0/(kT)  [K_c in volume/molecule]
Kc := Lam(mu)^3*q:
Kp := Kc*p0/(k*T):
dG := -NA*k*T*ln(Kp):
# with q = sum g e^{-E/kT}: d ln q/dT = <E>/(k T^2)
qT := add(gg[i]*exp(-EE[i]/(k*T)), i = 1 .. 3):
Em := add(gg[i]*EE[i]*exp(-EE[i]/(k*T)), i = 1 .. 3)/qT:
CHECK("d ln q/dT = <E>/(k T^2)", simplify(diff(ln(qT), T) - Em/(k*T^2))):
KpT := eval(Kp, q = qT):
dH := NA*k*T^2*diff(ln(KpT), T):
CHECK("dH0 = R T^2 d ln K/dT = N_A <E> - (5/2) R T  (Lambda^3 ~ T^(-3/2) and 1/kT ~ T^(-1))",
      simplify(dH - (NA*Em - 5/2*NA*k*T)) assuming T > 0, k > 0, mu > 0, h > 0):
dGT := eval(dG, q = qT):
dS := (dH - dGT)/T:
CHECK("dS0 = -d(dG0)/dT (Gibbs-Helmholtz)", simplify(dS + diff(dGT, T)) assuming T > 0, k > 0, mu > 0, h > 0, p0 > 0):
CHECK("dS0 = N_A <E>/T - (5/2) R + R ln K", simplify(dS - (NA*Em/T - 5/2*NA*k + NA*k*ln(KpT))) assuming T > 0, k > 0, mu > 0, h > 0, p0 > 0):
dCp := diff(NA*Em - 5/2*NA*k*T, T):
E2m := add(gg[i]*EE[i]^2*exp(-EE[i]/(k*T)), i = 1 .. 3)/qT:
CHECK("dCp0 = N_A var(E)/(k T^2) - (5/2) R", simplify(dCp - (NA*(E2m - Em^2)/(k*T^2) - 5/2*NA*k))):
NOTE("The -3/2 RT comes from the relative kinetic energy the pair loses on binding, and the -RT from Delta n_gas = -1."):

# numbers: prefactor of K as a function of mu (u) and T (K), dimensionless q
Digits := 16:
hh := 6.62607015e-34: kB := 1.380649e-23: uu := 1.66053906660e-27: pp0 := 1e5:
pref := evalf(eval((h^2/(2*Pi*k))^(3/2)*p0/k, [h = hh, k = kB, p0 = pp0])/uu^(3/2)):
printf("      K = %.6f * q / (mu[u]^(3/2) T[K]^(5/2))\n", pref):
CHECK("K = 38.540 q/(mu^(3/2) T^(5/2)) (mu in u, T in K, p0 = 1 bar; the blind reference gives 38.5404)",
      `if`(abs(pref - 38.5404) < 1e-3, 0, 1)):

# ---------------------------------------------------------------------
SECTION("3. Figure 9 of the article: dG with the three species at the same pressure p"):
dGp := dG0 - NA*k*T*ln(p/p0):
CHECK("dG(p) = dG0 + RT ln( (pAB/p0)/((pA/p0)(pB/p0)) ) with pA = pB = pAB = p  =>  dG0 - RT ln(p/p0)",
      simplify(dG0 + NA*k*T*ln((p/p0)/((p/p0)*(p/p0))) - dGp) assuming p > 0, p0 > 0):
Rg := 8.314462618:
printf("      p = 1e-3 mbar = 1e-6 bar: -RT ln(p/p0) = %.3f kJ/mol at 90 K and %.3f kJ/mol at 200 K\n",
       -Rg*90*ln(1e-6)/1000, -Rg*200*ln(1e-6)/1000):
NOTE("This dG > 0 does not mean the complex 'does not exist': at equilibrium, the complexed fraction of A is x = K pB/p0/(1 + K pB/p0)."):
# species balance with B in excess ([B] fixed): AB = Kc A B and A + AB = A0
solAB := solve({nAB = Kc*nA*nBx, nA + nAB = nA0}, {nA, nAB}):
CHECK("[AB]/[A]0 = K_c[B]/(1 + K_c[B]) solves AB = K_c A B with A + AB = A0 (B in excess)",
      simplify(eval(nAB, solAB)/nA0 - Kc*nBx/(1 + Kc*nBx))):
CHECK("and K_c [B] = K pB/p0 with K_c = K kT/p0 and [B] = pB/kT (ideal gas)",
      simplify((Kv*kT/p0)*(pB/kT) - Kv*pB/p0)):

# ---------------------------------------------------------------------
SECTION("4. Classical limit of the bound states: momenta with |p|^2/2mu < -V(r)"):
# momentum integral restricted to p < p_max, in units of Lambda: (1/Lambda^3... ) -> regularized gamma
pint := 4*Pi*int(p^2*exp(-p^2/(2*mu*k*T)), p = 0 .. pm)/(2*Pi*mu*k*T)^(3/2):
pm2 := sqrt(-2*mu*Vr):
reg := GAMMA(3/2) - GAMMA(3/2, -Vr/(k*T)):
CHECK("(2 pi mu kT)^(-3/2) int_{p<pmax} e^{-p^2/2mu kT} d^3p = P(3/2, -V/kT) (regularized incomplete gamma)",
      simplify(eval(pint, pm = pm2) - reg/GAMMA(3/2)) assuming mu > 0, k > 0, T > 0, Vr < 0):
NOTE("Hence K_c^cl = 4 pi int r^2 e^{-V/kT} P(3/2, -V/kT) dr over V < 0: what DVRKing checks against the quantum K_c"):
NOTE("(test_vdw, output/18_dvrking_tests.txt: quantum/classical ratio for an LJ with mu = 100 u)."):

SUMMARY():
