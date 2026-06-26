import numpy as np
from scipy import stats
# ---------- inputs ----------
mu0    = 959.0
sigma0 = 88.5
data   = np.array([950, 898, 993, 926, 937, 912, 1006, 988, 960, 979])
n      = len(data)
alpha  = 0.05
# ---------- non-trivial calculations only----------
print("=" * 60)
print("TASK 4")
print("=" * 60)
# critical value of standard normal (lower-tail)
z_crit = stats.norm.ppf(alpha)
print("\nz_alpha = Phi^(-1)(alpha)")
print(f"z_alpha = {z_crit:.4f}")
# one-sided p-value for the observed z
xbar = data.mean()
z    = (xbar - mu0) / (sigma0 / np.sqrt(n))
p_val = stats.norm.cdf(z)
print("\np = Phi(z)")
print(f"p = {p_val:.4f}")
# -------- t-test (sigma unknown) --------
# Bessel-corrected sample standard deviation
s = data.std(ddof=1)
print("\ns = sample standard deviation (Bessel-corrected)")
print(f"s = {s:.4f}")
# critical value of Student's t with n-1 degrees of freedom
t_crit = stats.t.ppf(alpha, df=n-1)
print(f"\nt_alpha,(n-1) = {t_crit:.4f}")
# one-sided p-value for the observed t
t = (xbar - mu0) / (s / np.sqrt(n))
p_t = stats.t.cdf(t, df=n-1)
print("\np_t = F_t(t)")
print(f"p_t = {p_t:.4f}")