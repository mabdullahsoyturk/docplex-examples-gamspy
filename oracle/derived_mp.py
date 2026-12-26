"""Reference value of the transportation tutorial, computed with scipy."""

import numpy as np
from scipy.optimize import linprog

cost = np.array([[2, 0, 4], [0, 5, 3]])
supply = np.kron(np.eye(2), np.ones(3))
demand = -np.kron(np.ones(2), np.eye(3))
result = linprog(cost.ravel(), A_ub=np.vstack([supply, demand]), b_ub=[15, 20, -7, -10, -15])
print("transportation", result.fun)
