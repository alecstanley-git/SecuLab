import numpy as np
from numba import njit


@njit(fastmath=True)
def fast_cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    An optimised drop-in replacement for np.cross() using Numba's math optimisation
    """
    n = a.shape[0]
    c = np.empty((n, 3), dtype=a.dtype)
    for i in range(n):
        c[i, 0] = a[i, 1] * b[i, 2] - a[i, 2] * b[i, 1]
        c[i, 1] = a[i, 2] * b[i, 0] - a[i, 0] * b[i, 2]
        c[i, 2] = a[i, 0] * b[i, 1] - a[i, 1] * b[i, 0]
    return c
