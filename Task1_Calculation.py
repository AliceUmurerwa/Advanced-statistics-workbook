import numpy as np
p = 0.74
E_X   = 1 * p + 0 * (1 - p)        # = 0.74
Var_X = p * (1 - p)                # = 0.1924
print(E_X, Var_X)