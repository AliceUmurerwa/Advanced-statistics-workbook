import numpy as np
from numpy.linalg import solve, inv, norm
import matplotlib.pyplot as plt

# ---------- the 22 data points (x_i, y_i) ----------
raw = [(-3, 152852.19), (10, -16756030749.11), (3, -189213.72),
       (-17, -1009641368101.45), (-5, 8696700.45), (-1, 30.95),
       (-7, 77854475.39), (5, -24533891.48), (14, -433454133246.42),
       (13, -223603536711.32), (17, -2928124361071.16),
       (-12, -18419079111.01), (-8, 98270752.99), (0, 5.11),
       (1, 9.96), (9, -6471049466.01), (2, -4002.13),
       (18, -4958190862723.9), (19, -8821995263772.13),
       (-16, -538473397282.6), (-4, 1501523.83), (12, -97983621402.28)]
data = np.array(raw, dtype=float)
x, y = data[:, 0], data[:, 1]
n   = len(x)
d   = 10                              # polynomial degree
p   = d + 1                           # number of coefficients (alpha_0 .. alpha_10)

# ---------- rescale x to u = x / max|x|  ----------
# This brings every column of the design matrix into [-1, 1] and stabilises the math.
s   = 19.0
u   = x / s
Phi = np.vander(u, N=p, increasing=True)    # design matrix in u-space

# ridge penalty matrix: no penalty on the intercept, unit penalty on the rest
D = np.diag([0.0] + [1.0] * d)

# helper: solve (Phi^T Phi + lambda D) beta = Phi^T y
def ridge_u(lam):
    return solve(Phi.T @ Phi + lam * D, Phi.T @ y)

# ---------- scan a grid of lambda for the LOO-CV curve and the solution path ----
log10_lams = np.linspace(-12, 8, 401)
lams       = 10.0 ** log10_lams
loo        = np.zeros_like(lams)
path_u     = np.zeros((len(lams), p))

for j, lam in enumerate(lams):
    A      = Phi.T @ Phi + lam * D
    Ainv   = inv(A)
    H      = Phi @ Ainv @ Phi.T               # the "hat" matrix
    h      = np.diag(H)
    beta   = Ainv @ Phi.T @ y
    path_u[j] = beta
    resid  = y - Phi @ beta
    denom  = np.where(np.abs(1.0 - h) < 1e-14, 1e-14, 1.0 - h)
    loo[j] = np.sum((resid / denom) ** 2)     # leave-one-out RSS

j_star   = int(np.argmin(loo))
lam_star = lams[j_star]
print(f"optimal lambda from LOO-CV = {lam_star:.4e}  (log10 = {np.log10(lam_star):.2f})")

# the three fits we will display on the data panel
beta_ols  = ridge_u(0.0)
beta_star = ridge_u(lam_star)
beta_big  = ridge_u(1e4)

# ---------- figure: three panels in one row ----------
fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(16, 5.0))

# =================== left panel: data with three polynomial fits ===========
u_dense    = np.linspace(-1.05, 1.05, 800)
Phi_dense  = np.vander(u_dense, N=p, increasing=True)
x_dense    = u_dense * s

axA.scatter(x, y, color='crimson', edgecolor='black', s=45, zorder=5,
            label=f'data (n = {n})')
axA.plot(x_dense, Phi_dense @ beta_ols,   color='#1f4e79', linewidth=1.8,
         label='OLS  (lambda = 0)')
axA.plot(x_dense, Phi_dense @ beta_star,  color='darkorange', linewidth=2.0,
         linestyle='--',
         label=f'Ridge  (lambda* = {lam_star:.1e})')
axA.plot(x_dense, Phi_dense @ beta_big,   color='green', linewidth=1.4,
         linestyle=':', label='Ridge  (lambda = 10^4, strong)')

# y spans about 14 orders of magnitude, so use a signed-log scale
axA.set_yscale('symlog', linthresh=1e2)
axA.set_xlim(-20, 22)
axA.set_xlabel('x')
axA.set_ylabel('y  (symlog scale, threshold = 100)')
axA.set_title('Data with three polynomial fits')
axA.legend(loc='lower left', fontsize=9, framealpha=0.95)
axA.grid(True, linestyle=':', alpha=0.5)

# =================== middle panel: leave-one-out CV curve =================
axB.plot(log10_lams, loo, color='#1f4e79', linewidth=2.0)
axB.scatter([np.log10(lam_star)], [loo[j_star]],
            color='darkorange', s=70, edgecolor='black', zorder=5,
            label=f'lambda* = 10^{np.log10(lam_star):.2f}')
axB.set_yscale('log')
axB.set_xlabel('log10 lambda  (in u-space)')
axB.set_ylabel('leave-one-out RSS  (log scale)')
axB.set_title('Choice of penalty by LOO cross-validation')
axB.legend(loc='upper left', fontsize=10)
axB.grid(True, linestyle=':', alpha=0.5)

# =================== right panel: ridge solution path =====================
colors = plt.cm.tab20(np.linspace(0, 1, p))
for k in range(p):
    axC.plot(log10_lams, path_u[:, k], color=colors[k], linewidth=1.6,
             label=f'beta_{k} (u-space)')
axC.axvline(np.log10(lam_star), color='darkorange', linewidth=1.4,
            linestyle='--', label='lambda*')
axC.set_xlabel('log10 lambda')
axC.set_ylabel('coefficient value  (u-space)')
axC.set_title('Ridge solution path')
axC.legend(loc='upper right', fontsize=7, ncol=2, framealpha=0.9)
axC.grid(True, linestyle=':', alpha=0.5)

# ---------- save and show ----------
plt.tight_layout()
plt.savefig('task5_combined.png', dpi=150)
plt.show()