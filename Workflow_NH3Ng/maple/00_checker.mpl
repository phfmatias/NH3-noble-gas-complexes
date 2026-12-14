# =====================================================================
#  00_checker.mpl
#  Mini-harness for symbolic checks used by the scripts of this project.
#  Loaded by all the other scripts via:  read "maple/00_checker.mpl";
#  Maple 18 / pure ASCII (avoids encoding problems in the Windows console).
# =====================================================================

_nok      := 0:
_nfail    := 0:
_failures := []:

# ---- aggressive reduction to zero ------------------------------------
_zero := proc(e)
  local z;
  z := e;
  try z := simplify(z)  catch: end try;
  try z := radnormal(z) catch: end try;
  try z := simplify(z)  catch: end try;
  try z := expand(z)    catch: end try;
  try z := simplify(z)  catch: end try;
  return z;
end proc:

# ---- symbolic test: the expression must vanish identically -----------
CHECK := proc(lbl, e)
  global _nok, _nfail, _failures;
  local z;
  z := _zero(e);
  if z = 0 then
    printf("  [ OK  ] %s\n", lbl);
    _nok := _nok + 1;
  else
    printf("  [FAIL ] %s\n", lbl);
    printf("          nonzero residual = %a\n", z);
    _nfail := _nfail + 1;
    _failures := [op(_failures), lbl];
  end if;
  NULL;
end proc:

# ---- numerical test: substitutes random rationals and requires zero --
#      (safety net for expressions that simplify does not close)
CHECK_NUM := proc(lbl, e, vars, ntries)
  global _nok, _nfail, _failures;
  local k, v, rule, val, ok, worst;
  ok    := true;
  worst := 0;
  for k from 1 to ntries do
    rule := [seq(v = (rand(3..97)()/rand(2..11)()), v in vars)];
    val  := eval(e, rule);
    val  := evalf(val, 40);
    if type(val, numeric) then
      if abs(val) > worst then worst := abs(val) end if;
      if abs(val) > 1e-28 then ok := false; break end if;
    else
      ok := false; break;
    end if;
  end do;
  if ok then
    printf("  [ OK  ] %s   (%d random samples, |res| < %a)\n", lbl, ntries, evalf(worst,3));
    _nok := _nok + 1;
  else
    printf("  [FAIL ] %s\n", lbl);
    printf("          sample = %a  ->  %a\n", rule, evalf(val,20));
    _nfail := _nfail + 1;
    _failures := [op(_failures), lbl];
  end if;
  NULL;
end proc:

# ---- vector test: all components must vanish -------------------------
CHECK_VEC := proc(lbl, v)
  global _nok, _nfail, _failures;
  local comps, z, bad, k;
  comps := convert(v, list);
  bad   := [];
  for k from 1 to nops(comps) do
    z := _zero(comps[k]);
    if z <> 0 then bad := [op(bad), [k, z]] end if;
  end do;
  if bad = [] then
    printf("  [ OK  ] %s\n", lbl);
    _nok := _nok + 1;
  else
    printf("  [FAIL ] %s\n", lbl);
    printf("          nonzero components = %a\n", bad);
    _nfail := _nfail + 1;
    _failures := [op(_failures), lbl];
  end if;
  NULL;
end proc:

# ---- test that MUST fail (used to expose errata in the text) ---------
CHECK_ERRATUM := proc(lbl, e)
  global _nok, _nfail, _failures;
  local z;
  z := _zero(e);
  if z <> 0 then
    printf("  [ERRATUM CONFIRMED] %s\n", lbl);
    printf("                      discrepancy = %a\n", z);
    _nok := _nok + 1;
  else
    printf("  [FAIL ] a discrepancy was expected, but the result is zero: %s\n", lbl);
    _nfail := _nfail + 1;
    _failures := [op(_failures), lbl];
  end if;
  NULL;
end proc:

# ---- negative control: a wrong version that MUST give a discrepancy ----
#      (same logic as CHECK_ERRATUM, but it is nobody's erratum: prints [CTRL ])
CHECK_CTRL := proc(lbl, e)
  global _nok, _nfail, _failures;
  local z;
  z := _zero(e);
  if z <> 0 then
    printf("  [CTRL ] %s
", lbl);
    printf("          discrepancy = %a
", z);
    _nok := _nok + 1;
  else
    printf("  [FAIL ] the control should give a discrepancy, but the result is zero: %s
", lbl);
    _nfail := _nfail + 1;
    _failures := [op(_failures), lbl];
  end if;
  NULL;
end proc:

HEADING := proc(t)
  printf("\n=====================================================================\n");
  printf(" %s\n", t);
  printf("=====================================================================\n");
  NULL;
end proc:

SECTION := proc(t)
  printf("\n--- %s ---\n", t);
  NULL;
end proc:

NOTE := proc(t)
  printf("  (i) %s\n", t);
  NULL;
end proc:

SUMMARY := proc()
  global _nok, _nfail, _failures;
  printf("\n---------------------------------------------------------------------\n");
  printf("SCRIPT SUMMARY: %d checks OK, %d failures.\n", _nok, _nfail);
  if _nfail > 0 then printf("FAILURES: %a\n", _failures) end if;
  printf("---------------------------------------------------------------------\n");
  NULL;
end proc:

# ---- note on what was removed ----------------------------------------
# The original harness carried utilities for Cartesian tensor algebra
# (COORD, RMAG, KD, TUPLAS, DINVR), inherited from another project. None is
# used here, and COORD/RMAG introduce the symbols x, y, z in the global scope -
# while y and z are precisely the central variables of this chapter.
# They were removed so that there is no doubt about the scope.

printf("[00] check harness loaded (Maple %s).\n", kernelopts(version));
