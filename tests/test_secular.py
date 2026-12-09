# Note: this test file was written with the assistance of AI (Claude).

import numpy as np
import pytest

from seculab.bodies import Orbit, System
from scipy.integrate import solve_ivp

from seculab.secular import octupole, quadrupole, rhs_test_particle

N_HAT = np.array([0.0, 0.0, 1.0])  # outer orbit normal used throughout


def random_state(seed):
    """A random physical (j, e) pair: |j|^2 + |e|^2 = 1 and j perpendicular to e."""
    rng = np.random.default_rng(seed)
    orbit = Orbit.from_elements(
        1.0, 1.0, 1.0,
        ecc=rng.uniform(0.0, 0.99),
        inc=rng.uniform(0.0, np.pi),
        omega=rng.uniform(-np.pi, np.pi),
        Omega=rng.uniform(-np.pi, np.pi),
    )
    return orbit.j, orbit.e


def energy(j, e, n_hat=N_HAT):
    """Quadrupole double-averaged potential, up to a constant prefactor."""
    return 1 - 6 * (e @ e) - 3 * (j @ n_hat) ** 2 + 15 * (e @ n_hat) ** 2


def random_eps(seed, size=0.05):
    """A random octupole vector in the outer orbit's plane (it lies along e_out)."""
    v = np.random.default_rng(1000 + seed).normal(size=3)
    v -= (v @ N_HAT) * N_HAT
    return size * v / np.linalg.norm(v)


def total_energy(j, e, eps, n_hat=N_HAT):
    """Quadrupole + octupole potential in the same normalisation as energy().

    The relative factor 75/8 is fixed by requiring d(energy)/dtau = 0 under the
    combined equations of motion (cf. the octupole potential in LML15 / Naoz 2016).
    """
    A = 1.6 * (e @ e) - 0.2 - 7 * (e @ n_hat) ** 2 + (j @ n_hat) ** 2
    phi_oct = (e @ eps) * A + 2 * (e @ n_hat) * (j @ eps) * (j @ n_hat)
    return energy(j, e, n_hat) + 75 / 8 * phi_oct


def triple(ecc, inc, omega=np.pi / 2):
    """Test-particle triple with the outer orbit in the reference plane."""
    inner = Orbit.from_elements(1.0, 1e-3, 1.0, ecc, inc, omega, 0.0)
    outer = Orbit.from_elements(1.001, 1.0, 100.0, 0.0, 0.0, 0.0, 0.0)
    return System([inner, outer])


# ---------- quadrupole(): instantaneous rates ----------
# Each invariant I(j, e) is conserved iff dI/dtau = grad(I) . (dj, de) = 0 everywhere.


def test_rates_are_3_vectors():
    dj, de = quadrupole(*random_state(0), N_HAT)

    assert dj.shape == (3,)
    assert de.shape == (3,)


@pytest.mark.parametrize("seed", range(20))
def test_rates_preserve_invariants(seed):
    j, e = random_state(seed)
    dj, de = quadrupole(j, e, N_HAT)

    assert j @ dj + e @ de == pytest.approx(0.0, abs=1e-14)  # |j|^2 + |e|^2
    assert dj @ e + j @ de == pytest.approx(0.0, abs=1e-14)  # j . e
    assert dj @ N_HAT == pytest.approx(0.0, abs=1e-14)  # j_z (axisymmetry)

    dE = -12 * (e @ de) - 6 * (j @ N_HAT) * (dj @ N_HAT) + 30 * (e @ N_HAT) * (de @ N_HAT)
    assert dE == pytest.approx(0.0, abs=1e-13)  # quadrupole energy


@pytest.mark.parametrize("inc", [0.0, 0.5, 1.2, np.pi / 2, 2.5])
def test_circular_orbit_is_a_fixed_point(inc):
    # e = 0 stays exactly 0; any growth needs a seed eccentricity
    j = np.array([0.0, -np.sin(inc), np.cos(inc)])
    _, de = quadrupole(j, np.zeros(3), N_HAT)

    np.testing.assert_array_equal(de, 0.0)


def test_rhs_is_quadrupole_plus_octupole_in_state_order():
    j, e = random_state(1)
    eps = random_eps(1)
    dj_q, de_q = quadrupole(j, e, N_HAT)
    dj_o, de_o = octupole(j, e, N_HAT, eps)
    dy = rhs_test_particle(0.0, np.concatenate([j, e]), N_HAT, eps)

    np.testing.assert_allclose(dy, np.concatenate([dj_q + dj_o, de_q + de_o]), atol=1e-15)


# ---------- System.integrate(): full trajectories ----------


def test_integrate_output_layout():
    system = triple(0.1, np.radians(70))
    t, y = system.integrate(5.0, n_out=101)

    assert t.shape == (101,)
    assert y.shape == (6, 101)
    assert t[0] == 0.0
    assert t[-1] == pytest.approx(5.0)
    np.testing.assert_array_equal(y[:, 0], system.state()[:6])


def test_integration_conserves_invariants():
    # HD 80606-like: high inclination, so e reaches ~0.995 and stresses the integrator
    system = triple(0.1, np.radians(85.6), omega=0.0)
    t, y = system.integrate(50.0, n_out=5000)
    j, e = y[:3], y[3:]

    norm = np.sum(j * j, axis=0) + np.sum(e * e, axis=0)
    dot = np.sum(j * e, axis=0)
    E = 1 - 6 * np.sum(e * e, axis=0) - 3 * j[2] ** 2 + 15 * e[2] ** 2

    assert np.linalg.norm(e, axis=0).max() > 0.99  # confirms it actually got there
    assert np.abs(norm - 1).max() < 1e-8
    assert np.abs(dot).max() < 1e-8
    assert np.abs(j[2] - j[2, 0]).max() < 1e-8
    assert np.abs(E - E[0]).max() < 1e-8


@pytest.mark.parametrize("inc_deg", [45, 60, 75, 85])
def test_maximum_eccentricity_matches_analytic(inc_deg):
    # For e_0 -> 0: e_max = sqrt(1 - (5/3) cos^2 i_0)  (e.g. Naoz 2016, eq. 4)
    inc = np.radians(inc_deg)
    t, y = triple(1e-3, inc).integrate(40.0, n_out=20_000)
    e_max = np.linalg.norm(y[3:], axis=0).max()

    assert e_max == pytest.approx(np.sqrt(1 - 5 / 3 * np.cos(inc) ** 2), abs=2e-3)


@pytest.mark.parametrize("inc_deg", [10, 30, 38])
def test_no_eccentricity_growth_below_critical_inclination(inc_deg):
    # Below arccos(sqrt(3/5)) = 39.2 deg the circular orbit is stable
    t, y = triple(1e-3, np.radians(inc_deg)).integrate(40.0, n_out=2000)

    assert np.linalg.norm(y[3:], axis=0).max() < 0.01


# ---------- octupole(): instantaneous rates ----------


def test_octupole_vanishes_for_zero_eps():
    dj, de = octupole(*random_state(2), N_HAT, np.zeros(3))

    np.testing.assert_array_equal(dj, 0.0)
    np.testing.assert_array_equal(de, 0.0)


def test_octupole_is_linear_in_eps():
    j, e = random_state(3)
    eps = random_eps(3)
    dj1, de1 = octupole(j, e, N_HAT, eps)
    dj2, de2 = octupole(j, e, N_HAT, 2 * eps)

    np.testing.assert_allclose(dj2, 2 * dj1, atol=1e-15)
    np.testing.assert_allclose(de2, 2 * de1, atol=1e-15)


@pytest.mark.parametrize("seed", range(20))
def test_octupole_rates_preserve_invariants(seed):
    j, e = random_state(seed)
    eps = random_eps(seed)
    dj_q, de_q = quadrupole(j, e, N_HAT)
    dj_o, de_o = octupole(j, e, N_HAT, eps)
    dj, de = dj_q + dj_o, de_q + de_o

    assert j @ dj_o + e @ de_o == pytest.approx(0.0, abs=1e-15)  # |j|^2 + |e|^2
    assert dj_o @ e + j @ de_o == pytest.approx(0.0, abs=1e-15)  # j . e

    # Total energy: gradient by central differences, so only ~1e-8 accurate
    y, h = np.concatenate([j, e]), 1e-6
    grad = [
        (total_energy(*np.split(y + h * dy, 2), eps) - total_energy(*np.split(y - h * dy, 2), eps)) / (2 * h)
        for dy in np.eye(6)
    ]
    assert np.dot(grad, np.concatenate([dj, de])) == pytest.approx(0.0, abs=1e-8)


def test_octupole_breaks_jz_conservation():
    # The octupole potential is not axisymmetric, so the torque has a component along n_hat
    j, e = random_state(4)
    dj, _ = octupole(j, e, N_HAT, random_eps(4))

    assert abs(dj @ N_HAT) > 1e-4


# ---------- octupole through System.integrate() ----------


def octupole_triple(eps_oct, inc, ecc=0.01, m_planet=1e-9):
    """Near test-particle triple whose |eps_vec| equals eps_oct (e_out = 0.5)."""
    e_out = 0.5
    mass_factor = (1.0 - m_planet) / (1.0 + m_planet)
    a_out = mass_factor * e_out / (1 - e_out**2) / eps_oct
    inner = Orbit.from_elements(1.0, m_planet, 1.0, ecc, np.radians(inc), 0.0, 0.0)
    outer = Orbit.from_elements(1.0 + m_planet, 1.0, a_out, e_out, 0.0, 0.0, 0.0)
    return System([inner, outer])


def test_integrate_builds_lml15_octupole_vector():
    # Unequal masses and a rotated outer pericentre so every factor of eps_vec matters
    inner = Orbit.from_elements(1.0, 0.3, 1.0, 0.2, 1.2, 0.4, 0.0)
    outer = Orbit.from_elements(1.3, 0.8, 15.0, 0.6, 0.0, 1.0, 0.5)
    system = System([inner, outer])

    expected_eps = (1.0 - 0.3) / 1.3 * (1.0 / 15.0) * outer.e / (1 - 0.6**2)
    tau = np.linspace(0.0, 5.0, 11)
    ref = solve_ivp(
        rhs_test_particle, (0.0, 5.0), system.state()[:6], args=(N_HAT, expected_eps),
        method="DOP853", rtol=1e-10, atol=1e-12, t_eval=tau,
    )
    _, y = system.integrate(5.0, n_out=11)

    np.testing.assert_allclose(y, ref.y, atol=1e-9)


def test_equal_mass_inner_binary_has_no_octupole():
    # (m0 - m1) = 0 switches the octupole off even with an eccentric outer orbit
    inner = Orbit.from_elements(1.0, 1.0, 1.0, 0.1, np.radians(80), 0.0, 0.0)
    outer = Orbit.from_elements(2.0, 0.5, 20.0, 0.5, 0.0, 0.0, 0.0)
    _, y = System([inner, outer]).integrate(30.0, n_out=500)

    assert np.abs(y[2] - y[2, 0]).max() < 1e-9  # j_z conserved


def test_octupole_flips_orbit():
    # eps = 0.01 at i0 = 85 deg flips through 90 deg (prograde -> retrograde) near tau ~ 51
    # and drives e beyond the quadrupole limit sqrt(1 - 5/3 cos^2 85) = 0.9937
    _, y = octupole_triple(0.01, 85).integrate(100.0, n_out=20_000)

    assert y[2, 0] > 0 and y[2].min() < 0
    assert np.linalg.norm(y[3:], axis=0).max() > 0.999


def test_integration_with_octupole_conserves_invariants():
    system = octupole_triple(0.01, 85)
    eps = 0.01 * np.array([1.0, 0.0, 0.0])  # outer pericentre along x
    _, y = system.integrate(100.0, n_out=5000)
    j, e = y[:3], y[3:]

    norm = np.sum(j * j, axis=0) + np.sum(e * e, axis=0)
    dot = np.sum(j * e, axis=0)
    E = np.array([total_energy(j[:, k], e[:, k], eps) for k in range(y.shape[1])])

    assert np.abs(norm - 1).max() < 1e-8
    assert np.abs(dot).max() < 1e-8
    assert np.abs(E - E[0]).max() < 1e-7
