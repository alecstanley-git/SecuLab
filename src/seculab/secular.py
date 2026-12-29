"""
Secular equations of motion
"""

from typing import NamedTuple

import numpy as np
from numba import njit
from numpy.typing import NDArray

from seculab.math import fast_cross


@njit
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


@njit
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


@njit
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


@njit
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


@njit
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


@njit
def single_averaging_inner(
    j_in: NDArray[np.float64],
    e_in: NDArray[np.float64],
    n_hat: NDArray[np.float64],
    e_out: NDArray[np.float64],
    eps_sa: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Correction to double averaging by Luo, Katz & Dong 2016, eq 39. Rates in tau.
    """

    v_out = fast_cross(n_hat, e_out)  # in the outer plane, perpendicular to e_out

    e_e = e_in @ e_in
    j_n, e_n = j_in @ n_hat, e_in @ n_hat
    j_x, e_x = j_in @ e_out, e_in @ e_out
    j_y, e_y = j_in @ v_out, e_in @ v_out

    P = (
        (
            3 * (1 - 3 * j_n**2 + 24 * e_e - 15 * e_n**2)
            + 5 * j_x**2
            - j_y**2
            + 65 * e_x**2
            + 35 * e_y**2
        )
        * n_hat
        + 10 * (e_n * e_x + j_n * j_x) * e_out
        - 2 * (25 * e_n * e_y + j_n * j_y) * v_out
    )
    Q = (
        144 * j_n * e_in
        + (-90 * j_n * e_n + 10 * j_x * e_x - 50 * j_y * e_y) * n_hat
        + 10 * (e_n * j_x + 13 * j_n * e_x) * e_out
        + 10 * (7 * j_n * e_y - 5 * e_n * j_y) * v_out
    )

    prefactor = 3 / 64 * eps_sa

    dj_in = prefactor * (fast_cross(j_in, P) + fast_cross(e_in, Q))
    de_in = prefactor * (fast_cross(j_in, Q) + fast_cross(e_in, P))

    return dj_in, de_in


@njit
def pseudo_synchronous_spin(e_e: float) -> float:
    """
    Spin / mean motion at which the orbit averaged tidal torque vanishes (Hut 1981)
    """

    f1 = 1 + 15 / 2 * e_e + 45 / 8 * e_e**2 + 5 / 16 * e_e**3
    f2 = 1 + 3 * e_e + 3 / 8 * e_e**2
    return f1 / (f2 * (1 - e_e) ** 1.5)


@njit
def tidal_dissipation_inner(
    j_in: NDArray[np.float64],
    e_in: NDArray[np.float64],
    spin: float,
    rate: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Equilibrium tide with constant time lag (Fabrycky & Tremaine 2007, eqs. A1-A2).
    spin is in units of mean motion, rate is t_K/t_F at the current a_in
    """

    e_e = e_in @ e_in
    j_sq = 1.0 - e_e

    V = 9 * (
        (1 + 15 / 4 * e_e + 15 / 8 * e_e**2 + 5 / 64 * e_e**3) / j_sq**6.5
        - 11 / 18 * spin * (1 + 3 / 2 * e_e + 1 / 8 * e_e**2) / j_sq**5
    )
    W = (1 + 15 / 2 * e_e + 45 / 8 * e_e**2 + 5 / 16 * e_e**3) / j_sq**6.5 - spin * (
        1 + 3 * e_e + 3 / 8 * e_e**2
    ) / j_sq**5

    return -rate * W * j_in, -rate * V * e_in


class RhsParams(NamedTuple):
    """
    integration constants, dimensionless and evaluated at the initial state.
    terms that default to 0 get switched off
    """

    ang_momentum_ratio: float  # L_in / L_out for circular orbits, 0 = no back reaction
    mu_oct: float  # octupole strength without the e_out / (1 - e_out^2) factor
    jout0_cubed: float  # (1 - e_out^2)^(3/2)
    eps_gr: float = 0.0  # 1PN precession rate * t_K
    eps_tide: float = 0.0  # tidal bulge precession rate * t_K
    eps_sa_circ: float = 0.0  # single averaging strength for a circular outer orbit
    tidal_rate: float = 0.0  # t_K / t_F, tidal dissipation


@njit
def rhs(
    tau: float,
    y: NDArray[np.float64],
    params: RhsParams,
) -> NDArray[np.float64]:
    """
    dy/dtau for y = [j_in, e_in, j_out, e_out], the state of both orbits.
    """
    j_state, e_in, j_out, e_out = y[:3], y[3:6], y[6:9], y[9:]

    # Tides shrink a_in, j_state is in units of the initial L_circ
    e_e = float(e_in @ e_in)
    alpha = float(j_state @ j_state) / (1.0 - e_e)
    sqrt_alpha = alpha**0.5
    j_in = j_state / sqrt_alpha
    mu_oct = params.mu_oct * alpha

    # Everything set by the outer orbit is recomputed from the current state
    jnorm_out = np.linalg.norm(j_out)
    n_hat = j_out / jnorm_out
    eps_vec = mu_oct * e_out / jnorm_out**2
    s = (
        alpha**1.5 * params.jout0_cubed / jnorm_out**3
    )  # current torque strength relative to t_K

    # Inner orbit
    dj_in_quad, de_in_quad = quadrupole_inner(j_in, e_in, n_hat)
    dj_in_oct, de_in_oct = octupole_inner(j_in, e_in, n_hat, eps_vec)
    dj_in = sqrt_alpha * s * (dj_in_quad + dj_in_oct)
    de_in = s * (de_in_quad + de_in_oct)
    de_in += short_range_inner(
        j_in, e_in, params.eps_gr * alpha**-2.5, params.eps_tide * alpha**-6.5
    )

    # Outer orbit
    dj_out = -params.ang_momentum_ratio * dj_in
    de_out = (
        params.ang_momentum_ratio
        * sqrt_alpha
        * s
        / jnorm_out
        * (
            quadrupole_outer(j_in, e_in, n_hat, e_out)
            + octupole_outer(j_in, e_in, n_hat, e_out, eps_vec, mu_oct)
        )
    )

    # Inner orbit only: must come after dj_out which reuses dj_in
    dj_in_sa, de_in_sa = single_averaging_inner(
        j_in, e_in, n_hat, e_out, params.eps_sa_circ * alpha**1.5 / jnorm_out**3
    )
    dj_in = dj_in + sqrt_alpha * s * dj_in_sa
    de_in = de_in + s * de_in_sa

    # Tidal torques act between inner orbit and spins, but not outer orbit
    dj_in_diss, de_in_diss = tidal_dissipation_inner(
        j_state, e_in, pseudo_synchronous_spin(e_e), params.tidal_rate * alpha**-8
    )
    dj_in = dj_in + dj_in_diss
    de_in = de_in + de_in_diss

    return np.concatenate((dj_in, de_in, dj_out, de_out))


def migration_finished(tau: float, y: NDArray[np.float64], params: RhsParams) -> float:
    """
    Stops the integration once e_in < 0.01 and a_in < a_in(0) / 2
    """

    e_e = float(y[3:6] @ y[3:6])
    alpha = float(y[:3] @ y[:3]) / (1.0 - e_e)
    return max(e_e**0.5 - 0.01, alpha - 0.5)


migration_finished.terminal = True  # pyright: ignore[reportFunctionMemberAccess]
