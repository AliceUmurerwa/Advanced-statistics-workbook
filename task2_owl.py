import numpy as np
from scipy import optimize
import matplotlib.pyplot as plt

# define the survival function and density
def S(y):
    return (89/99)*np.exp(-2*y**2) + (10/99)*np.exp(-7*y**2)

def f(y):
    return (89/99)*4*y*np.exp(-2*y**2) + (10/99)*14*y*np.exp(-7*y**2)

# -------- moments (mean and variance) --------
w1, w2 = 89/99, 10/99
s1_sq, s2_sq = 1/4, 1/14

EY  = w1 * np.sqrt(s1_sq) * np.sqrt(np.pi/2) \
    + w2 * np.sqrt(s2_sq) * np.sqrt(np.pi/2)
EY2 = w1 * (2 * s1_sq) + w2 * (2 * s2_sq)
VarY = EY2 - EY**2
SDY  = np.sqrt(VarY)

print(f"E(Y)    = {EY:.6f} hours  ({EY*60:.2f} min)")
print(f"Var(Y)  = {VarY:.6f} h^2")
print(f"SD(Y)   = {SDY:.6f} h     ({SDY*60:.2f} min)")

# -------- quartiles via root-finding --------
def quantile(prob):
    return optimize.brentq(lambda y: (1 - S(y)) - prob, 0, 5)

Q1 = quantile(0.25)
Q2 = quantile(0.50)   # the median
Q3 = quantile(0.75)
IQR = Q3 - Q1

print(f"\nQ1     = {Q1:.6f} h  ({Q1*60:.2f} min)")
print(f"Median = {Q2:.6f} h  ({Q2*60:.2f} min)")
print(f"Q3     = {Q3:.6f} h  ({Q3*60:.2f} min)")
print(f"IQR    = {IQR:.6f} h")

# create the smooth grid for the density curve
y_grid = np.linspace(0, 2, 1000)

# create one figure with two side-by-side panels
fig, (ax, ax3) = plt.subplots(1, 2, figsize=(14, 5.5))

# -------- panel 1 (left): density curve --------
ax.plot(y_grid, f(y_grid), color='#1f4e79', linewidth=2)
ax.fill_between(y_grid, 0, f(y_grid), color='#1f4e79', alpha=0.15)

ax.axvline(Q1, color='gray',       linestyle='--', linewidth=1.4,
           label=f'Q1 = {Q1:.3f} h')
ax.axvline(Q2, color='green',      linestyle='-',  linewidth=1.6,
           label=f'median = {Q2:.3f} h')
ax.axvline(EY, color='darkorange', linestyle='-',  linewidth=1.8,
           label=f'mean = {EY:.3f} h')
ax.axvline(Q3, color='gray',       linestyle='--', linewidth=1.4,
           label=f'Q3 = {Q3:.3f} h')

note = (f'Var(Y) = {VarY:.4f} h$^2$\n'
        f'SD(Y)  = {SDY:.4f} h')
ax.text(0.98, 0.97, note, transform=ax.transAxes,
        ha='right', va='top', fontsize=10,
        bbox=dict(boxstyle='round', facecolor='white',
                  alpha=0.9, edgecolor='gray'))

ax.set_xlabel('y (waiting time, hours)')
ax.set_ylabel('probability density f(y)')
ax.set_title('Density of the owl-waiting time')
ax.legend(loc='upper right')
ax.grid(True, linestyle=':', alpha=0.5)

# -------- panel 2 (right): per-minute probability histogram --------
minutes = np.arange(0, 121)
edges_hours = minutes / 60
bar_probs = S(edges_hours[:-1]) - S(edges_hours[1:])

ax3.bar(minutes[:-1] + 0.5, bar_probs, width=1.0,
        color='#5b9bd5', edgecolor='#1f4e79')

ax3.axvline(Q1*60, color='gray',       linestyle='--', linewidth=1.3,
            label=f'Q1 = {Q1*60:.1f} min')
ax3.axvline(Q2*60, color='green',      linestyle='-',  linewidth=1.5,
            label=f'median = {Q2*60:.1f} min')
ax3.axvline(EY*60, color='darkorange', linestyle='-',  linewidth=1.7,
            label=f'mean = {EY*60:.1f} min')
ax3.axvline(Q3*60, color='gray',       linestyle='--', linewidth=1.3,
            label=f'Q3 = {Q3*60:.1f} min')

ax3.set_xlabel('waiting time (minutes)')
ax3.set_ylabel('probability per minute')
ax3.set_title('Per-minute probability of hearing the owl')
ax3.legend(loc='upper right', fontsize=9)
ax3.grid(True, linestyle=':', alpha=0.5)

# save the combined figure and display it
plt.tight_layout()
plt.savefig('task2_owl_combined.png', dpi=150)
plt.show()