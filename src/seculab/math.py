import numpy as np
from numba import njit


@njit
def fast_cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Cross product of two 3-vectors, a faster replacement for np.cross() using Numba
    """
    c = np.empty(3)
    c[0] = a[1] * b[2] - a[2] * b[1]
    c[1] = a[2] * b[0] - a[0] * b[2]
    c[2] = a[0] * b[1] - a[1] * b[0]
    return c
