"""
Secular equations of motion
"""

import numpy as np
from numpy.typing import NDArray

from seculab.math import fast_cross


def quadrupole_inner(
    j_in: NDArray[np.float64], e_in: NDArray[np.float64], n_hat: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    The quadrupole Kozai-Lidov torque;
    Gives the secular rates d(j, e)/ (d tau) with tau = t / t_K
    n_hat is the unit normal of the perturbing outer orbit
    """

    j_n = j_in @ n_hat  # dot(cos(i_mut), sqrt(1-e^2))
    e_n = e_in @ n_hat  # component of e out of the outer orbit's plane

    dj_in = 0.75 * (j_n * fast_cross(j_in, n_hat) - 5 * e_n * fast_cross(e_in, n_hat))
    de_in = 0.75 * (
        j_n * fast_cross(e_in, n_hat)
        + 2 * fast_cross(j_in, e_in)
        - 5 * e_n * fast_cross(j_in, n_hat)
    )

    return dj_in, de_in


def quadrupole_outer(
    j_in: NDArray[np.float64],
    e_in: NDArray[np.float64],
    n_hat: NDArray[np.float64],
    e_out: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Quadrupole back reaction on just the outer eccentricity vector e_out.
    Returns only the bracketed term. The full rate is ang_momentum_ratio * s / jnorm_out * this
    """
    j_n = j_in @ n_hat
    e_n = e_in @ n_hat
    e_e = e_in @ e_in

    return -0.75 * (
        j_n * fast_cross(j_in, e_out)
        - 5 * e_n * fast_cross(e_in, e_out)
        + (0.5 - 3 * e_e + 12.5 * e_n**2 - 2.5 * j_n**2) * fast_cross(n_hat, e_out)
    )


def octupole_inner(
    j_in: NDArray[np.float64],
    e_in: NDArray[np.float64],
    n_hat: NDArray[np.float64],
    eps_vec: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    The higher order octupole torque.
    Calculates secular rates in tau.
    """

    # Define repeated dot products
    e_e = e_in @ e_in
    e_n = e_in @ n_hat
    e_eps = e_in @ eps_vec
    j_n = j_in @ n_hat
    j_eps = j_in @ eps_vec

    A = (8 / 5) * e_e - 1 / 5 - 7 * e_n**2 + j_n**2
    B = 2 * (e_eps * j_n + e_n * j_eps)
    C = 2 * (j_eps * j_n - 7 * e_eps * e_n)

    dj_in = -(75 / 64) * (
        B * fast_cross(j_in, n_hat)
        + C * fast_cross(e_in, n_hat)
        + 2 * e_n * j_n * fast_cross(j_in, eps_vec)
        + A * fast_cross(e_in, eps_vec)
    )
    de_in = -(75 / 64) * (
        2 * e_n * j_n * fast_cross(e_in, eps_vec)
        + A * fast_cross(j_in, eps_vec)
        + B * fast_cross(e_in, n_hat)
        + C * fast_cross(j_in, n_hat)
        + (16 / 5) * e_eps * fast_cross(j_in, e_in)
    )
    return dj_in, de_in


def octupole_outer(
    j_in: NDArray[np.float64],
    e_in: NDArray[np.float64],
    n_hat: NDArray[np.float64],
    e_out: NDArray[np.float64],
    eps_vec: NDArray[np.float64],
    mu_oct: float,
) -> NDArray[np.float64]:
    """
    Octupole back reaction on outer orbit's e_out vector using same normalisation as quadrupole_outer()
    Only the bracketed term, same as quadrupole_outer()
    """

    e_e = e_in @ e_in
    e_n = e_in @ n_hat
    e_eps = e_in @ eps_vec
    j_n = j_in @ n_hat
    j_eps = j_in @ eps_vec

    A = (8 / 5) * e_e - 1 / 5 - 7 * e_n**2 + j_n**2
    B = 2 * (e_eps * j_n + e_n * j_eps)
    C = 2 * (j_eps * j_n - 7 * e_eps * e_n)
    D = e_eps * (8 * e_e - 1 - 49 * e_n**2 + 7 * j_n**2) + 14 * j_eps * j_n * e_n

    return -(75 / 64) * (
        mu_oct * (A * fast_cross(n_hat, e_in) + 2 * e_n * j_n * fast_cross(n_hat, j_in))
        + C * fast_cross(e_out, e_in)
        + B * fast_cross(e_out, j_in)
        - D * fast_cross(e_out, n_hat)
    )


def short_range_inner(
    j_in: NDArray[np.float64],
    e_in: NDArray[np.float64],
    eps_gr: float,
    eps_tide: float,
) -> NDArray[np.float64]:
    """
    1PN GR + static tidal bulge precession of e_in about j_in (LML15 eqs. 40-43)
    """

    e_e = e_in @ e_in
    j_sq = 1.0 - e_e
    precession = eps_gr / j_sq + eps_tide * (1 + 1.5 * e_e + 0.125 * e_e**2) / j_sq**5
    return precession * fast_cross(j_in, e_in) / np.linalg.norm(j_in)


def rhs(
    tau: float,
    y: NDArray[np.float64],
    ang_momentum_ratio: float,
    mu_oct: float,
    jout0_cubed: float,
    eps_gr: float = 0.0,
    eps_tide: float = 0.0,
) -> NDArray[np.float64]:
    """
    dy/dtau for y = [j_in, e_in, j_out, e_out], the state of both orbits.
    """
    j_in, e_in, j_out, e_out = y[:3], y[3:6], y[6:9], y[9:]

    # Everything set by the outer orbit is recomputed from the current state
    jnorm_out = np.linalg.norm(j_out)
    n_hat = j_out / jnorm_out
    eps_vec = mu_oct * e_out / jnorm_out**2
    s = jout0_cubed / jnorm_out**3  # current torque strength relative to t_K

    # Inner orbit
    dj_in_quad, de_in_quad = quadrupole_inner(j_in, e_in, n_hat)
    dj_in_oct, de_in_oct = octupole_inner(j_in, e_in, n_hat, eps_vec)
    dj_in = s * (dj_in_quad + dj_in_oct)
    de_in = s * (de_in_quad + de_in_oct)
    de_in += short_range_inner(j_in, e_in, eps_gr, eps_tide)

    # Outer orbit
    dj_out = -ang_momentum_ratio * dj_in
    de_out = (
        ang_momentum_ratio
        * s
        / jnorm_out
        * (
            quadrupole_outer(j_in, e_in, n_hat, e_out)
            + octupole_outer(j_in, e_in, n_hat, e_out, eps_vec, mu_oct)
        )
    )

    return np.concatenate([dj_in, de_in, dj_out, de_out])
