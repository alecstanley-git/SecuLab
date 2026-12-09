"""
Secular equations of motion
"""

import numpy as np
from numpy.typing import NDArray


def quadrupole(
    j: NDArray[np.float64], e: NDArray[np.float64], n_hat: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    The quadrupole Kozai-Lidov torque;
    Gives the secular rates d(j, e)/ (d tau) with tau = t / t_K
    n_hat is the unit normal of the perturbing outer orbit
    """

    jn = j @ n_hat  # dot(cos(i_mut), sqrt(1-e^2))
    en = e @ n_hat  # component of e out of the outer orbit's plane

    dj = 0.75 * (jn * np.cross(j, n_hat) - 5 * en * np.cross(e, n_hat))
    de = 0.75 * (
        jn * np.cross(e, n_hat) + 2 * np.cross(j, e) - 5 * en * np.cross(j, n_hat)
    )

    return dj, de


def octupole(
    j: NDArray[np.float64],
    e: NDArray[np.float64],
    n_hat: NDArray[np.float64],
    eps_vec: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    The higher order octupole torque.
    Calculates secular rates in tau.
    """

    # Define repeated dot products
    e_e = e @ e
    e_n = e @ n_hat
    e_eps = e @ eps_vec
    j_n = j @ n_hat
    j_eps = j @ eps_vec

    A = (8 / 5) * e_e - 1 / 5 - 7 * e_n**2 + j_n**2
    B = 2 * (e_eps * j_n + e_n * j_eps)
    C = 2 * (j_eps * j_n - 7 * e_eps * e_n)

    dj = -(75 / 64) * (
        B * np.cross(j, n_hat)
        + C * np.cross(e, n_hat)
        + 2 * e_n * j_n * np.cross(j, eps_vec)
        + A * np.cross(e, eps_vec)
    )
    de = -(75 / 64) * (
        2 * e_n * j_n * np.cross(e, eps_vec)
        + A * np.cross(j, eps_vec)
        + B * np.cross(e, n_hat)
        + C * np.cross(j, n_hat)
        + (16 / 5) * e_eps * np.cross(j, e)
    )
    return dj, de


def rhs_test_particle(
    tau: float,
    y: NDArray[np.float64],
    n_hat: NDArray[np.float64],
    eps_vec: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    dy/dtau for y = [j,e] of the inner orbit. In this instance the outer is fixed
    """
    j, e = y[:3], y[3:]
    dj_q, de_q = quadrupole(j, e, n_hat)
    dj_o, de_o = octupole(j, e, n_hat, eps_vec)
    return np.concatenate([dj_q + dj_o, de_q + de_o])
