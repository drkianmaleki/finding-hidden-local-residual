"""Quick sanity checks (~10 s). Run BEFORE the full study:

    python test_sanity.py

Verifies that the trigger statistics reproduce their known large-sample
values (Gaussian: kurtosis 3, det H 2, sigma/MAD 1.4826) on 200k-sample
draws. Exits with status 1 if any check fails.
"""

import numpy as np
import scenarios as S
import stats_triggers as T

rng = np.random.default_rng(0)
N = 200_000
ok = True


def check(name, value, target, tol):
    global ok
    good = abs(value - target) <= tol
    ok &= good
    print(f"  {'PASS' if good else 'FAIL'}  {name}: {value:.4g} "
          f"(target {target} +/- {tol})")


print("Gaussian:")
x = S.gen_null(rng, 1, N)[0]
s = T.compute_stats(x)
check("kurtosis", s["kurtosis"], 3.0, 0.05)
check("det_H", s["det_H"], 2.0, 0.05)
check("sigma/MAD", s["sig_mad"], 1.4826, 0.02)
assert s["lamdeg_min"] > -0.01, "lambda_deg should be ~nonnegative for Gaussian"
print("  PASS  lamdeg_min > -0.01")
assert s["rephi_min"] > -0.02, "Re phi should stay ~nonnegative for Gaussian"
print("  PASS  rephi_min > -0.02")

print("Two-lump (d=1.28, s0=0.3; population kurtosis ~1.20):")
x = S.gen_two_lump(rng, 1, N, d=1.28, s0=0.3)[0]
s = T.compute_stats(x)
check("kurtosis (low)", s["kurtosis"], 1.20, 0.15)
assert s["det_H"] < 1.0, "det H should be well below 1 for strong lumps"
print(f"  PASS  det_H = {s['det_H']:.3f} < 1")
assert s["lamdeg_min"] < -0.02
print(f"  PASS  lamdeg_min = {s['lamdeg_min']:.3f} < 0 (r* = {s['r_star']})")
assert s["rephi_min"] < -0.3
print(f"  PASS  rephi_min = {s['rephi_min']:.3f} < -0.3")

print("Contamination (eps=.05, kappa=4):")
x = S.gen_contam(rng, 1, N, eps=0.05)[0]
s = T.compute_stats(x)
assert s["kurtosis"] > 6, "contamination should push kurtosis high"
print(f"  PASS  kurtosis = {s['kurtosis']:.2f} > 6")
assert s["det_H"] > 4
print(f"  PASS  det_H = {s['det_H']:.2f} > 4 (upper direction)")

print("Hetero (gamma=.6):")
x = S.gen_hetero(rng, 1, N, gamma=0.6)[0]
s = T.compute_stats(x)
assert s["kurtosis"] > 3.1, "scale mixture should be mildly leptokurtic"
print(f"  PASS  kurtosis = {s['kurtosis']:.3f} > 3.1 "
      f"(hetero pushes kurtosis UP, away from the lump direction)")

print("\nDiptest installed:", T.HAVE_DIPTEST,
      "" if T.HAVE_DIPTEST else "(pip install diptest to enable the dip trigger)")
print("\nALL SANITY CHECKS PASSED" if ok else "\nSOME CHECKS FAILED")
raise SystemExit(0 if ok else 1)
