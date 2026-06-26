import numpy as np
from scipy import stats
# ====================================================================
#   TASK 3 - calculations
# ====================================================================
# ---------- inputs ----------
T = np.array([59, 62, 118, 18, 31], dtype=float)
n       = len(T)
alpha_T = 10                            # shape parameter of T

print("=" * 60)
print("TASK 3")
print("=" * 60)
# sample mean
T_bar = T.mean()
print("\nT_bar = sum(T_i) / n")
print(f"      = {T.sum()} / {n}")
print(f"T_bar = {T_bar}")
# maximum-likelihood estimate of theta
theta_hat = T_bar / alpha_T
print("\ntheta_hat = T_bar / alpha_T")
print(f"          = {T_bar} / {alpha_T}")
print(f"theta_hat = {theta_hat}")
# estimated expectation of T
E_T_hat = alpha_T * theta_hat
print("\nE(T) = alpha_T * theta_hat")
print(f"     = {alpha_T} * {theta_hat}")
print(f"E(T) = {E_T_hat}")
# numerical cross-check: log-likelihood at the MLE
loglik_at_mle = np.sum(stats.gamma.logpdf(T, a=alpha_T, scale=theta_hat))
print("\nlog L(theta_hat) = sum_i log f_T(T_i ; alpha_T, theta_hat)")
print(f"log L(theta_hat) = {loglik_at_mle:.4f}")