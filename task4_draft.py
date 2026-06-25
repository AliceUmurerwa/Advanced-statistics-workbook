import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
import seaborn as sns

# ==========================================
# YOUR DATA
# ==========================================
sample = np.array([950, 898, 993, 926, 937, 912, 1006, 988, 960, 979])
mu0 = 959          # historical mean
sigma = 88.5       # known standard deviation
n = len(sample)    # 10
alpha = 0.05

# Sample statistics
x_bar = np.mean(sample)          # 954.9
se = sigma / np.sqrt(n)          # 27.986
z_obs = (x_bar - mu0) / se       # -0.1465
z_crit = stats.norm.ppf(alpha)   # -1.645
p_value = stats.norm.cdf(z_obs)  # 0.4418

# Critical boundary in original units
crit_boundary = mu0 + z_crit * se  # 912.97

print(f"Sample Mean: {x_bar:.2f} g")
print(f"Z-statistic: {z_obs:.4f}")
print(f"Critical Z: {z_crit:.3f}")
print(f"Critical mean boundary: {crit_boundary:.2f} g")
print(f"p-value: {p_value:.4f}")

# ==========================================
# PLOT 1: Sample Data Distribution
# ==========================================
plt.figure(figsize=(10, 5))

# Histogram of the sample
sns.histplot(sample, bins=8, kde=True, color='skyblue', edgecolor='black', alpha=0.7)

# Mark the historical mean and sample mean
plt.axvline(mu0, color='red', linestyle='--', linewidth=2, label=f'Historical Mean = {mu0} g')
plt.axvline(x_bar, color='darkgreen', linestyle='-', linewidth=2, label=f'Sample Mean = {x_bar:.1f} g')
plt.axvline(crit_boundary, color='orange', linestyle=':', linewidth=2, label=f'Critical Boundary = {crit_boundary:.1f} g')

plt.xlabel('Weight (grams)')
plt.ylabel('Frequency')
plt.title('Sample Weights of New Hammers')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# ==========================================
# PLOT 2: Standard Normal Distribution (Z-test)
# ==========================================
z_vals = np.linspace(-4, 4, 1000)
h0_curve = stats.norm.pdf(z_vals)

plt.figure(figsize=(10, 5))
plt.plot(z_vals, h0_curve, 'b-', linewidth=2, label='Null Distribution: N(0,1)')

# Shade the rejection region (left tail)
x_fill = np.linspace(-4, z_crit, 100)
plt.fill_between(x_fill, 0, stats.norm.pdf(x_fill), color='red', alpha=0.4, label=f'Rejection Region (α = {alpha})')

# Shade the p-value area (observed Z and further left)
x_pval = np.linspace(-4, z_obs, 100)
plt.fill_between(x_pval, 0, stats.norm.pdf(x_pval), color='orange', alpha=0.5, label=f'p-value = {p_value:.3f}')

# Mark the observed Z
plt.axvline(z_obs, color='darkgreen', linestyle='-', linewidth=2, label=f'Observed Z = {z_obs:.3f}')
plt.axvline(z_crit, color='red', linestyle='--', linewidth=2, label=f'Critical Z = {z_crit:.3f}')

plt.xlabel('Z-score')
plt.ylabel('Probability Density')
plt.title('Standard Normal Distribution: Hypothesis Test')
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# ==========================================
# PLOT 3: Sampling Distribution of the Mean
# ==========================================
# Under H0: mean = mu0, se = sigma/sqrt(n)
x_vals = np.linspace(mu0 - 4*se, mu0 + 4*se, 1000)
h0_mean_curve = stats.norm.pdf(x_vals, loc=mu0, scale=se)

plt.figure(figsize=(10, 5))
plt.plot(x_vals, h0_mean_curve, 'b-', linewidth=2, label='Sampling distribution under H₀')

# Rejection region in original units
x_fill2 = np.linspace(mu0 - 4*se, crit_boundary, 100)
plt.fill_between(x_fill2, 0, stats.norm.pdf(x_fill2, loc=mu0, scale=se), 
                 color='red', alpha=0.4, label=f'Rejection region (α = {alpha})')

# Mark the sample mean
plt.axvline(x_bar, color='darkgreen', linestyle='-', linewidth=2, label=f'Observed mean = {x_bar:.1f} g')
plt.axvline(crit_boundary, color='orange', linestyle='--', linewidth=2, label=f'Critical boundary = {crit_boundary:.1f} g')
plt.axvline(mu0, color='gray', linestyle=':', linewidth=1.5, label=f'H₀ mean = {mu0} g')

plt.xlabel('Sample Mean (grams)')
plt.ylabel('Probability Density')
plt.title('Sampling Distribution of the Sample Mean (Under H₀)')
plt.legend()
plt.grid(alpha=0.3)
plt.show()