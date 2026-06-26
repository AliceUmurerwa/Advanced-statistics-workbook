import numpy as np
from scipy import optimize, integrate

# ====================================================================
#   TASK 2 - non-trivial calculations only
# ====================================================================

# survival function and density
S = lambda y: (89/99)*np.exp(-2*y**2) + (10/99)*np.exp(-7*y**2)
f = lambda y: (89/99)*4*y*np.exp(-2*y**2) + (10/99)*14*y*np.exp(-7*y**2)

print("=" * 60)
print("TASK 2")
print("=" * 60)

# check that the density integrates to 1
total, _ = integrate.quad(f, 0, np.inf)
print("\nintegral of f(y) from 0 to infinity")
print(f"= {total:.6f}")

# E(Y^2): no clean closed form to do by hand
EY2, _ = integrate.quad(lambda y: y*y*f(y), 0, np.inf)
print("\nE(Y^2) = integral of y^2 * f(y) from 0 to infinity")
print(f"E(Y^2) = {EY2:.4f}")

# quartiles: solve S(q) = 0.75, 0.50, 0.25 numerically
Q1 = optimize.brentq(lambda y: (1 - S(y)) - 0.25, 0, 5)
Q2 = optimize.brentq(lambda y: (1 - S(y)) - 0.50, 0, 5)
Q3 = optimize.brentq(lambda y: (1 - S(y)) - 0.75, 0, 5)
print("\nQuartiles solve  S(q) = 0.75, 0.50, 0.25")
print(f"Q1 = {Q1:.4f}")
print(f"Q2 = {Q2:.4f}")
print(f"Q3 = {Q3:.4f}")