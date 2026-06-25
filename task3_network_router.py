import numpy as np
from scipy import stats
from math import lgamma
import matplotlib.pyplot as plt

# ---------- data ----------
T = np.array([59, 62, 118, 18, 31], dtype=float)
n       = len(T)            # number of observations
alpha_S = 5                 # shape of each individual lifetime S_i
alpha_T = 10                # shape of T = S_1 + S_2  (sum of two Gamma(5, theta))

# ---------- maximum-likelihood estimate ----------
# d/dtheta of the log-likelihood: -10n/theta + (sum T) / theta^2 = 0
# solving for theta gives theta_hat = sum(T) / (10 * n)  =  T_bar / 10
T_sum    = T.sum()
T_bar    = T.mean()
theta_hat = T_sum / (alpha_T * n)
E_T_hat   = alpha_T * theta_hat        # equals T_bar by construction

print(f"sum of T_i        = {T_sum}")
print(f"sample mean T_bar = {T_bar}")
print(f"MLE theta_hat     = {theta_hat}")
print(f"estimated E(T)    = {E_T_hat}")

# ---------- log-likelihood function ----------
# log L(theta) = const + (alpha_T - 1) * sum log T_i  -  n * alpha_T * log theta  -  (sum T) / theta
# The first two terms don't depend on theta but are included so the plot shows the true value.
def loglik(theta):
    const = -n * lgamma(alpha_T) + (alpha_T - 1) * np.sum(np.log(T))
    return const - alpha_T * n * np.log(theta) - T_sum / theta

# ---------- figure with two side-by-side panels ----------
fig, (axA, axB) = plt.subplots(1, 2, figsize=(14, 5.5))

# =================== left panel: log-likelihood ===================
thetas = np.linspace(2.5, 12, 500)
ll     = np.array([loglik(th) for th in thetas])

axA.plot(thetas, ll, color='#1f4e79', linewidth=2.2)
axA.axvline(theta_hat, color='darkorange', linewidth=1.6,
            label=f'theta_hat_MLE = {theta_hat}')
axA.scatter([theta_hat], [loglik(theta_hat)], color='darkorange',
            edgecolor='black', s=55, zorder=5)

axA.set_xlabel('theta (TB)')
axA.set_ylabel('log-likelihood  l(theta)')
axA.set_title('Log-likelihood as a function of theta')
axA.legend(loc='lower right', fontsize=10)
axA.grid(True, linestyle=':', alpha=0.5)

# small annotation box
axA.text(0.98, 0.10,
         f'theta_hat = T_bar / 10 = 288 / 50 = {theta_hat}\n'
         f'l(theta_hat) = {loglik(theta_hat):.3f}',
         transform=axA.transAxes, ha='right', va='bottom', fontsize=10,
         bbox=dict(boxstyle='round', facecolor='white',
                   alpha=0.95, edgecolor='gray'))

# =================== right panel: fitted density of T ===================
t_grid = np.linspace(0, 220, 1000)
pdf_T  = stats.gamma.pdf(t_grid, a=alpha_T, scale=theta_hat)

axB.plot(t_grid, pdf_T, color='#1f4e79', linewidth=2.2,
         label=f'fitted Gamma(alpha=10, theta={theta_hat})')
axB.fill_between(t_grid, 0, pdf_T, color='#1f4e79', alpha=0.10)

# five observed bandwidths as red rug marks
ymax = pdf_T.max()
for t in T:
    axB.plot([t, t], [0, ymax * 0.18], color='crimson', linewidth=1.8)
    axB.scatter([t], [0], color='crimson', edgecolor='black',
                linewidth=0.6, s=40, zorder=5)

axB.axvline(E_T_hat, color='darkorange', linewidth=1.6,
            label=f'estimated E(T) = alpha_T * theta_hat = {E_T_hat:.1f} TB')

# label the data values in a small white box
axB.text(0.02, 0.10, 'data: 59, 62, 118, 18, 31',
         transform=axB.transAxes, fontsize=10, va='bottom',
         bbox=dict(boxstyle='round', facecolor='white',
                   alpha=0.9, edgecolor='gray'))

axB.set_xlim(0, 220)
axB.set_xlabel('t (bandwidth-to-failure of dual-router system, TB)')
axB.set_ylabel('probability density')
axB.set_title('Estimated density of T = S_1 + S_2 with observed sample')
axB.legend(loc='upper right', fontsize=9)
axB.grid(True, linestyle=':', alpha=0.5)

# ---------- save and show ----------
plt.tight_layout()
plt.savefig('task3_combined.png', dpi=150)
plt.show()