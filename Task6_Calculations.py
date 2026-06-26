import numpy as np

# ---------- inputs ----------
a      = 3                # shape of each X_i in the likelihood
n      = 10               # sample size
xbar   = 20.99            # observed sample mean
alpha0 = 75               # prior shape   (xi_17)
beta0  = 69               # prior scale   (xi_18)

print("=" * 60)
print("TASK 6")
print("=" * 60)

# posterior shape (answer to a, part 1)
alpha_post = a * n + alpha0
print("\nalpha* = alpha_0 + 3n")
print(f"       = {alpha0} + {3*n}")
print(f"alpha* = {alpha_post}")

# posterior rate (answer to a, part 2)
rate_post = n * xbar + 1.0 / beta0
print("\n1/beta* = n * x_bar + 1/beta_0")
print(f"        = {n*xbar} + {1/beta0:.6f}")
print(f"1/beta* = {rate_post:.6f}")

# posterior mean (answer to b)
post_mean = alpha_post / rate_post
print("\ntheta_hat_SE = alpha* / (n*x_bar + 1/beta_0)")
print(f"theta_hat_SE = {post_mean:.4f}")

# posterior mode (answer to c)
post_mode = (alpha_post - 1) / rate_post
print("\ntheta_hat_MAP = (alpha* - 1) / (n*x_bar + 1/beta_0)")
print(f"theta_hat_MAP = {post_mode:.4f}")

# data-side weight in the precision-weighted average (cross-check that
# the data overwhelms the prior; not strictly needed by hand because
# 209.9/(209.9 + 0.0145) is doable, but useful for the report)
w_data = (n * xbar) / rate_post
print("\ndata-side weight in the precision-weighted average")
print(f"  w_data = n*x_bar / (n*x_bar + 1/beta_0)")
print(f"  w_data = {w_data:.6f}")