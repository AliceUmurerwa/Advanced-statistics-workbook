import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

# ---------- inputs ----------
a      = 3                # shape of each X_i in the likelihood
n      = 10               # sample size
x_bar  = 20.99            # observed sample mean
alpha0 = 75               # prior shape   (xi_17)
beta0  = 69               # prior scale   (xi_18)

# ---------- posterior parameters (scale parameterisation) ----------
# Prior      :  theta ~ Gamma(alpha0, beta0)            with f ~ theta^(alpha0-1) * exp(-theta/beta0)
# Likelihood :  L(theta) ~ theta^(3n) * exp(-theta * n*xbar)
# Posterior  :  theta | x ~ Gamma(alpha*, beta*)
#               alpha* = alpha0 + 3n
#               1/beta* = n*xbar + 1/beta0           (the "rate" of the posterior)
alpha_post = a * n + alpha0                       # = 105
rate_post  = n * x_bar + 1.0 / beta0              # ~ 209.91449
beta_post  = 1.0 / rate_post                      # ~ 0.0047638

# ---------- (b) Bayes estimate under squared-error loss = posterior mean ----------
post_mean = alpha_post * beta_post                # ~ 0.5002

# ---------- (c) Bayes estimate using the posterior mode --------------------------
post_mode = (alpha_post - 1) * beta_post          # ~ 0.4954

# ---------- a few reference points -------
prior_mean = alpha0 * beta0                       # = 5175 (very far from the data)
mle        = a / x_bar                            # ~ 0.1429

print(f"posterior shape alpha*       = {alpha_post}")
print(f"posterior rate  1/beta*      = {rate_post:.6f}")
print(f"posterior scale beta*        = {beta_post:.8f}")
print(f"posterior mean   (b)         = {post_mean:.6f}")
print(f"posterior mode   (c)         = {post_mode:.6f}")
print(f"prior mean (for reference)   = {prior_mean}")
print(f"MLE  3 / x_bar (for ref.)    = {mle:.6f}")

# ---------- figure with two side-by-side panels ----------
fig, (axA, axB) = plt.subplots(1, 2, figsize=(14, 5.5))

# =================== left panel: prior, likelihood, posterior on a log axis ==
th_grid    = np.logspace(-2, 4.5, 1500)
prior_pdf  = stats.gamma.pdf(th_grid, a=alpha0, scale=beta0)
post_pdf   = stats.gamma.pdf(th_grid, a=alpha_post, scale=beta_post)

# rescaled likelihood as a curve (its absolute height is meaningless,
# so we scale it to the height of the posterior peak for visual comparison)
ll  = a * n * np.log(th_grid) - n * x_bar * th_grid
ll -= ll.max()
lik = np.exp(ll)
lik_scaled = lik * (post_pdf.max() / lik.max())

axA.plot(th_grid, prior_pdf,   color='#2ca02c', linewidth=2.0,
         label=f'prior   Gamma(alpha0=75, beta0=69)')
axA.plot(th_grid, lik_scaled,  color='#1f4e79', linewidth=1.8, linestyle=':',
         label='likelihood L(theta)  (rescaled for visibility)')
axA.plot(th_grid, post_pdf,    color='darkorange', linewidth=2.2,
         label=f'posterior  Gamma(alpha*=105, beta*~0.00476)')

axA.set_xscale('log')
axA.set_xlabel('theta  (log scale)')
axA.set_ylabel('density')
axA.set_title('Prior, likelihood, and posterior on a common log-theta axis')
axA.legend(loc='upper left', fontsize=9, framealpha=0.95)
axA.grid(True, linestyle=':', alpha=0.5)

axA.annotate(f'prior mean = {prior_mean}',
             xy=(prior_mean, stats.gamma.pdf(prior_mean, a=alpha0, scale=beta0)),
             xytext=(800, 0.0005), fontsize=9,
             arrowprops=dict(arrowstyle='->', color='gray'))
axA.text(0.02, post_pdf.max() * 0.55, f'x_bar = {x_bar} in the data',
         fontsize=9, color='black')

# =================== right panel: posterior with mean and mode ===============
th_zoom   = np.linspace(0.30, 0.70, 1000)
post_zoom = stats.gamma.pdf(th_zoom, a=alpha_post, scale=beta_post)

axB.plot(th_zoom, post_zoom, color='darkorange', linewidth=2.2,
         label='posterior density')
axB.fill_between(th_zoom, 0, post_zoom, color='darkorange', alpha=0.15)

axB.axvline(post_mean, color='#c0504d', linewidth=2.0, linestyle='-',
            label=f'posterior mean = {post_mean:.4f}   (b)')
axB.axvline(post_mode, color='#1f4e79', linewidth=2.0, linestyle='--',
            label=f'posterior mode = {post_mode:.4f}   (c)')

axB.text(0.305, post_zoom.max() * 0.93,
         f'MLE = a / x_bar = 3 / {x_bar} ~ {mle:.4f}',
         fontsize=9,
         bbox=dict(boxstyle='round', facecolor='white',
                   alpha=0.95, edgecolor='gray'))

axB.set_xlim(0.30, 0.70)
axB.set_xlabel('theta')
axB.set_ylabel('posterior density')
axB.set_title('Posterior of theta with Bayes point estimates')
axB.legend(loc='upper right', fontsize=9, framealpha=0.95)
axB.grid(True, linestyle=':', alpha=0.5)

# ---------- save and show ----------
plt.tight_layout()
plt.savefig('task6_combined.png', dpi=150)
plt.show()