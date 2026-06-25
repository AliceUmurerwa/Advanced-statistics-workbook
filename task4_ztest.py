import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

# parameters
mu0, sigma0 = 959, 88.5
data = np.array([950, 898, 993, 926, 937, 912, 1006, 988, 960, 979])
n = len(data)

# test statistic
xbar = data.mean()
z = (xbar - mu0) / (sigma0 / np.sqrt(n))
p_value = stats.norm.cdf(z)
print(f"x_bar = {xbar}, z = {z:.4f}, p = {p_value:.4f}")

# plot the standard normal with the rejection region shaded
z_grid = np.linspace(-4, 4, 600)
pdf = stats.norm.pdf(z_grid)

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(z_grid, pdf, color='#1f4e79', linewidth=2)

# shade where Z < -1.645
mask = z_grid < -1.6449
ax.fill_between(z_grid[mask], 0, pdf[mask], color='crimson', alpha=0.4,
                label='rejection region')

# mark the observed z
ax.axvline(z, color='darkorange', linewidth=2,
           label=f'observed z = {z:.3f}')

ax.set_xlabel('test statistic z')
ax.set_ylabel('density')
ax.set_title('Decision rule for H1: mu < 959 at alpha = 0.05')
ax.legend()
ax.grid(True, linestyle=':', alpha=0.5)
plt.tight_layout()
plt.savefig('task4_ztest.png', dpi=150)
plt.show()