import numpy as np
import matplotlib.pyplot as plt

# ---------- parameters ----------
mu0    = 959.0      # historical mean (g)
sigma0 = 88.5       # historical standard deviation (g)
data   = np.array([950, 898, 993, 926, 937, 912, 1006, 988, 960, 979])
xbar   = data.mean()

# ---------- the normal density formula ----------
# f(x) = (1 / (sigma * sqrt(2*pi))) * exp( - (x - mu)^2 / (2 * sigma^2) )
def normal_pdf(x, mu, sigma):
    coefficient = 1.0 / (sigma * np.sqrt(2 * np.pi))
    exponent    = -((x - mu) ** 2) / (2 * sigma ** 2)
    return coefficient * np.exp(exponent)

# ---------- build a smooth curve ----------
# 600 evenly spaced points from 4 standard deviations below the mean
# to 4 standard deviations above (covers > 99.99% of the distribution).
x_grid = np.linspace(mu0 - 4*sigma0, mu0 + 4*sigma0, 600)
pdf    = normal_pdf(x_grid, mu0, sigma0)

# ---------- plot ----------
fig, ax = plt.subplots(figsize=(9, 5))

# the bell curve
ax.plot(x_grid, pdf, color='#1f4e79', linewidth=2,
        label=f'N(mu_0 = 959, sigma_0 = 88.5)  (historical)')
ax.fill_between(x_grid, 0, pdf, color='#1f4e79', alpha=0.10)

# the ten observed weights as red marks along the bottom
ymax = pdf.max()
for d in data:
    ax.plot([d, d], [0, ymax * 0.18], color='crimson', linewidth=1.8)
    ax.scatter([d], [0], color='crimson', edgecolor='black',
               linewidth=0.6, s=40, zorder=5)

# vertical reference lines for mu_0 and the sample mean
ax.axvline(mu0,  color='#1f4e79',  linewidth=1.5, linestyle='-',
           label=f'mu_0 = 959 g')
ax.axvline(xbar, color='darkorange', linewidth=1.7, linestyle='--',
           label=f'x_bar = {xbar} g  (sample mean)')

# cosmetics
ax.set_xlabel('Hammer weight (g)')
ax.set_ylabel('Probability density')
ax.set_title('Historical model and observed sample')
ax.legend(loc='upper right', fontsize=10)
ax.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.savefig('task4_left_panel.png', dpi=150)
plt.show()