import numpy as np
from numpy.linalg import lstsq, solve, inv, norm

# ====================================================================
#   TASK 5 - calculations
# ====================================================================

# ---------- data ----------
x = np.array([-3, 10, 3, -17, -5, -1, -7, 5, 14, 13, 17,
              -12, -8, 0, 1, 9, 2, 18, 19, -16, -4, 12], dtype=float)
y = np.array([152852.19, -16756030749.11, -189213.72,-1009641368101.45, 
              8696700.45, 30.95,77854475.39, -24533891.48, -433454133246.42,
              -223603536711.32, -2928124361071.16,-18419079111.01, 98270752.99, 
              5.11, 9.96,-6471049466.01, -4002.13, -4958190862723.9,
              -8821995263772.13, -538473397282.6,1501523.83, -97983621402.28])
n, p, s = len(x), 11, 19.0

# design matrices: original (X) and rescaled (Phi) with u = x/s
X   = np.vander(x,   N=p, increasing=True)
Phi = np.vander(x/s, N=p, increasing=True)

# penalty matrix in the rescaled basis (no penalty on the intercept)
D = np.diag([0.0] + [1.0] * (p - 1))

print("=" * 60)
print("TASK 5")
print("=" * 60)

# ---------- OLS via a numerically stable (SVD-based) solver ----------
beta_ols, *_ = lstsq(Phi, y, rcond=None)
alpha_ols    = beta_ols / (s ** np.arange(p))     # back to x-basis
RSS_ols      = float(np.sum((y - Phi @ beta_ols) ** 2))

print("\nOLS (SVD-based lstsq, in the rescaled u-basis, then back-transformed):")
print(f"  ||alpha_OLS||_2 = {norm(alpha_ols):.4e}")
print(f"  training RSS    = {RSS_ols:.4e}")

# ---------- LOO-CV scan to choose lambda ----------
log_lams = np.linspace(-12, 8, 401)
lams     = 10.0 ** log_lams
loo      = np.zeros_like(lams)

for j, lam in enumerate(lams):
    Ainv = inv(Phi.T @ Phi + lam * D)
    h    = np.diag(Phi @ Ainv @ Phi.T)
    b    = Ainv @ Phi.T @ y
    e    = y - Phi @ b
    loo[j] = np.sum((e / (1 - h)) ** 2)

lam_star = lams[np.argmin(loo)]
print("\nLOO-CV optimal penalty:")
print(f"  lambda* = {lam_star:.4e}")
print(f"  LOO(lambda*) = {loo[np.argmin(loo)]:.4e}")
print(f"  LOO(lambda=0) = {loo[0]:.4e}")

# ---------- ridge at lambda* ----------
beta_ridge = solve(Phi.T @ Phi + lam_star * D, Phi.T @ y)
alpha_ridge = beta_ridge / (s ** np.arange(p))
RSS_ridge   = float(np.sum((y - Phi @ beta_ridge) ** 2))

print(f"\nRidge at lambda*:")
print(f"  ||alpha_ridge||_2 = {norm(alpha_ridge):.4e}")
print(f"  training RSS      = {RSS_ridge:.4e}")

# ---------- coefficient table (back-transformed to x-basis) ----------
print("\nCoefficients (degree k, OLS, ridge):")
for k in range(p):
    print(f"  k = {k:2d}   alpha_OLS = {alpha_ols[k]:+.4e}   "
          f"alpha_ridge = {alpha_ridge[k]:+.4e}")

# ---------- condition number, as a numerical-stability check ----------
kappa_X    = np.linalg.cond(X.T @ X)
kappa_Phi  = np.linalg.cond(Phi.T @ Phi)
print(f"\ncondition number of X^T X    = {kappa_X:.4e}")
print(f"condition number of Phi^T Phi = {kappa_Phi:.4e}")