"""Stage 6 reference kernels and synthetic checks. Requires NumPy and SciPy."""
import numpy as np
from scipy.optimize import minimize


def fit(y, S, V, eta=0.01):
    # Coefficients are diagnostic loadings. Positive visual cone, semantic simplex cap.
    p = S.shape[1]
    X = np.column_stack((S, V))
    if X.shape[1] == 0:
        return np.empty(0), y @ y
    H = X.T @ X
    H[p:, p:] += np.eye(V.shape[1]) * eta
    g = X.T @ y
    scale = max(np.linalg.norm(H, ord=np.inf), 1e-10)
    con = [] if not p else [
        dict(
            type='ineq',
            fun=lambda a: 1 - a[:p].sum(),
            jac=lambda a: np.r_[-np.ones(p), np.zeros(len(a) - p)])
    ]
    opt = minimize(lambda a: (a @ H @ a / 2 - g @ a) / scale,
                   np.zeros(len(g)),
                   jac=lambda a: (H @ a - g) / scale,
                   method='SLSQP',
                   bounds=[(0, None)] * len(g),
                   constraints=con,
                   options={
                       'ftol': 1e-13,
                       'maxiter': 1500
                   })
    if not opt.success or opt.x[:p].sum() > 1 + 1e-7:
        raise RuntimeError(opt.message)
    a = opt.x
    return a, np.linalg.norm(y - X @ a)**2 + eta * (a[p:] @ a[p:])
