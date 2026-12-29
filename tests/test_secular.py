# Note: this test file was written with the assistance of AI (Claude).

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from seculab import constants as c
from seculab.bodies import Body, Orbit, PhysicsFlags, System
from seculab.math import fast_cross
from seculab.secular import (
    RhsParams,
    migration_finished,
    octupole_inner,
    octupole_outer,
    pseudo_synchronous_spin,
    quadrupole_inner,
    quadrupole_outer,
    rhs,
    short_range_inner,
    single_averaging_inner,
    tidal_dissipation_inner,
)

N_HAT = np.array([0.0, 0.0, 1.0])  # outer orbit normal used throughout
TEST_PARTICLE = PhysicsFlags(include_backreaction=False, include_single_averaging=False)
# The single-averaging correction acts on the inner orbit only and adds its own potential, so
# tests of the total angular momentum or of the other potentials have to leave it out
NO_SINGLE_AVERAGING = PhysicsFlags(include_single_averaging=False)


def random_state(seed):
    """A random physical (j, e) pair: |j|^2 + |e|^2 = 1 and j perpendicular to e."""
    rng = np.random.default_rng(seed)
    orbit = Orbit.from_elements(
        Body(1.0), Body(1.0), 1.0,
        ecc=rng.uniform(0.0, 0.99),
        inc=rng.uniform(0.0, np.pi),
        omega=rng.uniform(-np.pi, np.pi),
        Omega=rng.uniform(-np.pi, np.pi),
    )
    return orbit.j, orbit.e


def random_full_state(seed):
    """Random y = [j_in, e_in, j_out, e_out], both orbits physical, any orientation."""
    j_in, e_in = random_state(seed)
    rng = np.random.default_rng(500 + seed)
    outer = Orbit.from_elements(
        Body(1.0), Body(1.0), 1.0,
        ecc=rng.uniform(0.05, 0.9),
        inc=rng.uniform(0.0, np.pi),
        omega=rng.uniform(-np.pi, np.pi),
        Omega=rng.uniform(-np.pi, np.pi),
    )
    return np.concatenate([j_in, e_in, outer.j, outer.e])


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


def potential(y, mu_oct):
    """
    Full double-averaged potential of both orbits, as a function of the 12-vector y.
    The j_out powers carry the t_K and eps_vec dependence on the outer orbit, so this
    is conserved by the back-reaction equations for any L ratio (up to a constant factor).
    """
    j_in, e_in, j_out, e_out = y[:3], y[3:6], y[6:9], y[9:]
    jnorm_out = np.linalg.norm(j_out)
    n_hat = j_out / jnorm_out
    j_n, e_n, e_e = j_in @ n_hat, e_in @ n_hat, e_in @ e_in

    phi_quad = -(1 / 8) * (1 - 6 * e_e - 3 * j_n**2 + 15 * e_n**2) / jnorm_out**3
    A = 1.6 * e_e - 0.2 - 7 * e_n**2 + j_n**2
    phi_oct = (
        -(75 / 64)
        * mu_oct
        * ((e_in @ e_out) * A + 2 * e_n * (j_in @ e_out) * j_n)
        / jnorm_out**5
    )
    return phi_quad + phi_oct


def gradient(f, y, h=1e-7):
    """Central-difference gradient, accurate to ~1e-9 relative."""
    eye = np.eye(len(y))
    return np.array([(f(y + h * d) - f(y - h * d)) / (2 * h) for d in eye])


def rhs_fixed_outer(tau, y, n_hat, eps_vec):
    """Independent reference for the test-particle limit: inner orbit only, outer frozen."""
    j, e = y[:3], y[3:]
    dj_q, de_q = quadrupole_inner(j, e, n_hat)
    dj_o, de_o = octupole_inner(j, e, n_hat, eps_vec)
    return np.concatenate([dj_q + dj_o, de_q + de_o])


def triple(ecc, inc, omega=np.pi / 2):
    """Test-particle triple with the outer orbit in the reference plane."""
    inner = Orbit.from_elements(Body(1.0), Body(1e-3), 1.0, ecc, inc, omega, 0.0)
    outer = Orbit.from_elements(Body(1.001), Body(1.0), 100.0, 0.0, 0.0, 0.0, 0.0)
    return System([inner, outer])


# ---------- quadrupole_inner(): instantaneous rates ----------
# Each invariant I(j, e) is conserved iff dI/dtau = grad(I) . (dj, de) = 0 everywhere.


def test_rates_are_3_vectors():
    dj, de = quadrupole_inner(*random_state(0), N_HAT)

    assert dj.shape == (3,)
    assert de.shape == (3,)


@pytest.mark.parametrize("seed", range(20))
def test_rates_preserve_invariants(seed):
    j, e = random_state(seed)
    dj, de = quadrupole_inner(j, e, N_HAT)

    assert j @ dj + e @ de == pytest.approx(0.0, abs=1e-14)  # |j|^2 + |e|^2
    assert dj @ e + j @ de == pytest.approx(0.0, abs=1e-14)  # j . e
    assert dj @ N_HAT == pytest.approx(0.0, abs=1e-14)  # j_z (axisymmetry)

    dE = -12 * (e @ de) - 6 * (j @ N_HAT) * (dj @ N_HAT) + 30 * (e @ N_HAT) * (de @ N_HAT)
    assert dE == pytest.approx(0.0, abs=1e-13)  # quadrupole energy


@pytest.mark.parametrize("inc", [0.0, 0.5, 1.2, np.pi / 2, 2.5])
def test_circular_orbit_is_a_fixed_point(inc):
    # e = 0 stays exactly 0; any growth needs a seed eccentricity
    j = np.array([0.0, -np.sin(inc), np.cos(inc)])
    _, de = quadrupole_inner(j, np.zeros(3), N_HAT)

    np.testing.assert_array_equal(de, 0.0)


# ---------- rhs(): assembly and the test-particle limit ----------


def fixed_outer_state(seed, e_out=0.5, mu_oct=0.04):
    """y with a random inner orbit and an outer orbit whose normal is N_HAT."""
    j, e = random_state(seed)
    jnorm_out = np.sqrt(1 - e_out**2)
    E = e_out * np.array([np.cos(0.3), np.sin(0.3), 0.0])
    y = np.concatenate([j, e, jnorm_out * N_HAT, E])
    eps = mu_oct * E / jnorm_out**2
    return y, eps, jnorm_out


def test_rhs_inner_block_is_quadrupole_plus_octupole():
    y, eps, jnorm_out = fixed_outer_state(1)
    j, e = y[:3], y[3:6]
    dj_q, de_q = quadrupole_inner(j, e, N_HAT)
    dj_o, de_o = octupole_inner(j, e, N_HAT, eps)

    # jout0_cubed = jnorm_out^3 means s = 1: the outer orbit is still at its initial e_out
    dy = rhs(0.0, y, RhsParams(0.0, 0.04, jnorm_out**3))

    assert dy.shape == (12,)
    np.testing.assert_allclose(dy[:6], np.concatenate([dj_q + dj_o, de_q + de_o]), atol=1e-15)


def test_rhs_zero_ratio_freezes_outer_orbit():
    y, _, jnorm_out = fixed_outer_state(2)
    dy = rhs(0.0, y, RhsParams(0.0, 0.04, jnorm_out**3))

    np.testing.assert_array_equal(dy[6:], 0.0)


def test_rhs_rescales_rates_by_current_outer_timescale():
    # The t_K defining tau has (1 - e_out,0^2)^(3/2) frozen in; the torque scales as 1/j_out^3,
    # so every rate is multiplied by s = (j_out,0 / j_out)^3
    y = random_full_state(3)
    jnorm_out = np.linalg.norm(y[6:9])
    reference = rhs(0.0, y, RhsParams(0.3, 0.05, jnorm_out**3))  # s = 1
    rescaled = rhs(0.0, y, RhsParams(0.3, 0.05, 0.2))  # s = 0.2 / jnorm_out^3

    np.testing.assert_allclose(rescaled, reference * 0.2 / jnorm_out**3, rtol=1e-13)


def test_octupole_switches_off_with_zero_mu_oct():
    y = random_full_state(4)
    j_in, e_in, j_out, e_out = y[:3], y[3:6], y[6:9], y[9:]
    n_hat = j_out / np.linalg.norm(j_out)
    dy = rhs(0.0, y, RhsParams(0.0, 0.0, 1.0))
    dj, de = quadrupole_inner(j_in, e_in, n_hat)
    s = 1.0 / np.linalg.norm(j_out) ** 3

    np.testing.assert_allclose(dy[:6], s * np.concatenate([dj, de]), atol=1e-15)
    np.testing.assert_array_equal(octupole_outer(j_in, e_in, n_hat, e_out, 0 * e_out, 0.0), 0.0)


# ---------- back-reaction: instantaneous rates ----------


def test_outer_rates_are_3_vectors():
    y = random_full_state(0)
    j_in, e_in, j_out, e_out = y[:3], y[3:6], y[6:9], y[9:]
    n_hat = j_out / np.linalg.norm(j_out)

    assert quadrupole_outer(j_in, e_in, n_hat, e_out).shape == (3,)
    assert octupole_outer(j_in, e_in, n_hat, e_out, 0.05 * e_out, 0.05).shape == (3,)


@pytest.mark.parametrize("seed", range(20))
def test_backreaction_preserves_constraints_of_both_orbits(seed):
    y = random_full_state(seed)
    dy = rhs(0.0, y, RhsParams(0.7, 0.05, 0.6))

    for k in (0, 6):  # inner block, outer block
        j, e, dj, de = y[k : k + 3], y[k + 3 : k + 6], dy[k : k + 3], dy[k + 3 : k + 6]
        assert j @ dj + e @ de == pytest.approx(0.0, abs=1e-13)  # |j|^2 + |e|^2
        assert dj @ e + j @ de == pytest.approx(0.0, abs=1e-13)  # j . e


@pytest.mark.parametrize("seed", range(10))
def test_backreaction_conserves_total_angular_momentum(seed):
    # L_in j_in + L_out j_out is constant, i.e. dj_out = -(L_in / L_out) dj_in.
    # When dissipation is added this must still only use the interaction torques.
    y = random_full_state(seed)
    ratio = 0.37
    dy = rhs(0.0, y, RhsParams(ratio, 0.05, 0.8))

    np.testing.assert_allclose(dy[0:3] * ratio + dy[6:9], 0.0, atol=1e-15)


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("mu_oct", [0.0, 0.05])
def test_backreaction_conserves_potential(seed, mu_oct):
    # The decisive check of the outer eccentricity equations: grad(Phi) . dy/dtau = 0.
    # This is what fails for Evgeni's octupole de_B (seculab_main.py lines 1032-1044).
    y = random_full_state(seed)
    ratio = np.random.default_rng(seed).uniform(0.05, 2.0)
    dy = rhs(0.0, y, RhsParams(ratio, mu_oct, 0.8))
    grad = gradient(lambda x: potential(x, mu_oct), y)

    assert grad @ dy == pytest.approx(0.0, abs=1e-7 * np.linalg.norm(grad) * np.linalg.norm(dy))


@pytest.mark.parametrize("seed", range(10))
def test_quadrupole_backreaction_conserves_outer_eccentricity(seed):
    # Every term of quadrupole_outer is (vector) x e_out, so |e_out| is constant at quadrupole order
    y = random_full_state(seed)
    j_in, e_in, j_out, e_out = y[:3], y[3:6], y[6:9], y[9:]
    de_out = quadrupole_outer(j_in, e_in, j_out / np.linalg.norm(j_out), e_out)

    assert e_out @ de_out == pytest.approx(0.0, abs=1e-15)


def test_backreaction_is_linear_in_ratio():
    y = random_full_state(5)
    dy1 = rhs(0.0, y, RhsParams(0.1, 0.05, 0.8))
    dy2 = rhs(0.0, y, RhsParams(0.3, 0.05, 0.8))

    np.testing.assert_array_equal(dy1[:6], dy2[:6])  # inner rates don't depend on L ratio
    np.testing.assert_allclose(dy2[6:], 3 * dy1[6:], rtol=1e-13)


# ---------- back-reaction: comparison with Evgeni's code ----------


def evgeni_rates(monkeypatch, system, short_range=False, single_averaging=False):
    """
    Evgeni's dy/dt with everything but the quadrupole, octupole and back-reaction
    switched off, converted to dy/dtau by multiplying by t_K. The conservative short-range
    forces and the single-averaging corrections can be switched on with the two arguments.
    """
    sl = pytest.importorskip("evgeni.seculab_main")
    for flag in [
        "galactic_tide_flag", "quad_flag", "conservative_extra_forces_flag", "GW_flag",
        "single_averaging_flag", "diss_tides_flag", "dynamical_variables_flag",
        "stopping_roche_limit_flag", "stopping_MA_stability_flag", "stopping_rs_flag",
        "stopping_rlo_flag", "stopping_user_defined_flag",
    ]:
        monkeypatch.setattr(sl, flag, False)
    monkeypatch.setattr(sl, "conservative_extra_forces_flag", short_range)
    monkeypatch.setattr(sl, "single_averaging_flag", single_averaging)
    # Octupole must stay on: with it off, back-reaction raises UnboundLocalError there
    monkeypatch.setattr(sl, "octupole_flag", True)
    monkeypatch.setattr(sl, "backreaction_flag", True)

    inner, outer = system[0], system[1]
    dydt = sl.evolve_binaries_quad(
        system.state(), 0.0, 0.0, 0.0, 1.0,
        inner.body_in.m, inner.body_out.m, outer.body_out.m, 1e-10 * c.SOLAR_MASS,
        inner.a, outer.a, 1e10 * c.AU, 0.01,
        inner.body_in.R, inner.body_in.k, inner.body_out.R, inner.body_out.k,
        1.0, 1.0,  # viscous times: unused here
    )
    return np.asarray(dydt, dtype=float) * system.kozai_timescale()


def our_rates(system):
    inner, outer = system[0], system[1]
    ratio = inner.ang_momentum_circ() / outer.ang_momentum_circ()
    mu_oct = (inner.body_in.m - inner.body_out.m) / (inner.body_in.m + inner.body_out.m) * inner.a / outer.a
    jout0_cubed = (1 - np.linalg.norm(outer.e) ** 2) ** 1.5
    return rhs(0.0, system.state(), RhsParams(ratio, mu_oct, jout0_cubed))


def comparison_triple(m1, m2):
    msun = c.SOLAR_MASS
    inner = Orbit.from_elements(Body(m1 * msun), Body(m2 * msun), 3 * c.AU, 0.3, np.radians(70), 0.4, 0.2)
    outer = Orbit.from_elements(
        Body((m1 + m2) * msun), Body(0.9 * msun), 40 * c.AU, 0.4, np.radians(10), 1.1, 2.0
    )
    return System([inner, outer])


def test_matches_evgeni_for_equal_mass_inner_binary(monkeypatch):
    # m1 = m2 switches the octupole off, so the faulty octupole de_B terms drop out
    # and all 12 rates (quadrupole + quadrupole back-reaction) must agree
    system = comparison_triple(0.6, 0.6)

    np.testing.assert_allclose(
        our_rates(system), evgeni_rates(monkeypatch, system), rtol=1e-10, atol=1e-14
    )


def test_matches_evgeni_except_octupole_outer_eccentricity(monkeypatch):
    # With an octupole, the inner rates and dj_out agree. de_out does not, because
    # Evgeni's octupole de_B mixes unit and normalised j (see the potential test above)
    system = comparison_triple(1.0, 0.3)
    ours, evgeni = our_rates(system), evgeni_rates(monkeypatch, system)

    np.testing.assert_allclose(ours[:9], evgeni[:9], rtol=1e-10, atol=1e-14)


# ---------- System.integrate(): full trajectories, test-particle limit ----------


def test_integrate_output_layout():
    system = triple(0.1, np.radians(70))
    t, y = system.integrate(5.0, n_out=101)

    assert t.shape == (101,)
    assert y.shape == (12, 101)
    assert t[0] == 0.0
    assert t[-1] == pytest.approx(5.0)
    np.testing.assert_array_equal(y[:, 0], system.state())


def test_integration_conserves_invariants():
    # HD 80606-like: high inclination, so e reaches ~0.995 and stresses the integrator
    system = triple(0.1, np.radians(85.6), omega=0.0)
    t, y = system.integrate(50.0, n_out=5000, opts=TEST_PARTICLE)
    j, e = y[:3], y[3:6]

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
    t, y = triple(1e-3, inc).integrate(40.0, n_out=20_000, opts=TEST_PARTICLE)
    e_max = np.linalg.norm(y[3:6], axis=0).max()

    assert e_max == pytest.approx(np.sqrt(1 - 5 / 3 * np.cos(inc) ** 2), abs=2e-3)


@pytest.mark.parametrize("inc_deg", [10, 30, 38])
def test_no_eccentricity_growth_below_critical_inclination(inc_deg):
    # Below arccos(sqrt(3/5)) = 39.2 deg the circular orbit is stable
    t, y = triple(1e-3, np.radians(inc_deg)).integrate(40.0, n_out=2000, opts=TEST_PARTICLE)

    assert np.linalg.norm(y[3:6], axis=0).max() < 0.01


def test_no_backreaction_freezes_outer_orbit():
    system = triple(0.1, np.radians(70))
    _, y = system.integrate(20.0, n_out=200, opts=TEST_PARTICLE)

    np.testing.assert_array_equal(y[6:], np.tile(system.state()[6:, None], (1, 200)))


# ---------- octupole_inner(): instantaneous rates ----------


def test_octupole_vanishes_for_zero_eps():
    dj, de = octupole_inner(*random_state(2), N_HAT, np.zeros(3))

    np.testing.assert_array_equal(dj, 0.0)
    np.testing.assert_array_equal(de, 0.0)


def test_octupole_is_linear_in_eps():
    j, e = random_state(3)
    eps = random_eps(3)
    dj1, de1 = octupole_inner(j, e, N_HAT, eps)
    dj2, de2 = octupole_inner(j, e, N_HAT, 2 * eps)

    np.testing.assert_allclose(dj2, 2 * dj1, atol=1e-15)
    np.testing.assert_allclose(de2, 2 * de1, atol=1e-15)


@pytest.mark.parametrize("seed", range(20))
def test_octupole_rates_preserve_invariants(seed):
    j, e = random_state(seed)
    eps = random_eps(seed)
    dj_q, de_q = quadrupole_inner(j, e, N_HAT)
    dj_o, de_o = octupole_inner(j, e, N_HAT, eps)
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
    dj, _ = octupole_inner(j, e, N_HAT, random_eps(4))

    assert abs(dj @ N_HAT) > 1e-4


# ---------- octupole through System.integrate() ----------


def octupole_triple(eps_oct, inc, ecc=0.01, m_planet=1e-9):
    """Near test-particle triple whose |eps_vec| equals eps_oct (e_out = 0.5)."""
    e_out = 0.5
    mass_factor = (1.0 - m_planet) / (1.0 + m_planet)
    a_out = mass_factor * e_out / (1 - e_out**2) / eps_oct
    inner = Orbit.from_elements(Body(1.0), Body(m_planet), 1.0, ecc, np.radians(inc), 0.0, 0.0)
    outer = Orbit.from_elements(Body(1.0 + m_planet), Body(1.0), a_out, e_out, 0.0, 0.0, 0.0)
    return System([inner, outer])


def test_integrate_builds_lml15_octupole_vector():
    # Unequal masses and a rotated outer pericentre so every factor of eps_vec matters
    inner = Orbit.from_elements(Body(1.0), Body(0.3), 1.0, 0.2, 1.2, 0.4, 0.0)
    outer = Orbit.from_elements(Body(1.3), Body(0.8), 15.0, 0.6, 0.0, 1.0, 0.5)
    system = System([inner, outer])

    expected_eps = (1.0 - 0.3) / 1.3 * (1.0 / 15.0) * outer.e / (1 - 0.6**2)
    tau = np.linspace(0.0, 5.0, 11)
    ref = solve_ivp(
        rhs_fixed_outer, (0.0, 5.0), system.state()[:6], args=(N_HAT, expected_eps),
        method="DOP853", rtol=1e-10, atol=1e-12, t_eval=tau,
    )
    _, y = system.integrate(5.0, n_out=11, opts=TEST_PARTICLE)

    np.testing.assert_allclose(y[:6], ref.y, atol=1e-9)


def test_equal_mass_inner_binary_has_no_octupole():
    # (m0 - m1) = 0 switches the octupole off even with an eccentric outer orbit
    inner = Orbit.from_elements(Body(1.0), Body(1.0), 1.0, 0.1, np.radians(80), 0.0, 0.0)
    outer = Orbit.from_elements(Body(2.0), Body(0.5), 20.0, 0.5, 0.0, 0.0, 0.0)
    _, y = System([inner, outer]).integrate(30.0, n_out=500, opts=TEST_PARTICLE)

    assert np.abs(y[2] - y[2, 0]).max() < 1e-9  # j_z conserved


def test_include_octupole_flag_switches_octupole_off():
    # Unequal masses and eccentric outer orbit, so only the flag can remove the octupole
    inner = Orbit.from_elements(Body(1.0), Body(0.3), 1.0, 0.1, np.radians(80), 0.0, 0.0)
    outer = Orbit.from_elements(Body(1.3), Body(0.8), 15.0, 0.6, 0.0, 1.0, 0.0)
    system = System([inner, outer])
    no_oct = PhysicsFlags(
        include_octupole=False, include_backreaction=False, include_single_averaging=False
    )

    _, y_off = system.integrate(30.0, n_out=500, opts=no_oct)
    _, y_on = system.integrate(30.0, n_out=500, opts=TEST_PARTICLE)

    assert np.abs(y_off[2] - y_off[2, 0]).max() < 1e-9  # j_z conserved without octupole
    assert np.abs(y_on[2] - y_on[2, 0]).max() > 1e-4  # and broken with it


def test_octupole_flips_orbit():
    # eps = 0.01 at i0 = 85 deg flips through 90 deg (prograde -> retrograde) near tau ~ 51
    # and drives e beyond the quadrupole limit sqrt(1 - 5/3 cos^2 85) = 0.9937
    _, y = octupole_triple(0.01, 85).integrate(100.0, n_out=20_000, opts=TEST_PARTICLE)

    assert y[2, 0] > 0 and y[2].min() < 0
    assert np.linalg.norm(y[3:6], axis=0).max() > 0.999


def test_integration_with_octupole_conserves_invariants():
    system = octupole_triple(0.01, 85)
    eps = 0.01 * np.array([1.0, 0.0, 0.0])  # outer pericentre along x
    _, y = system.integrate(100.0, n_out=5000, opts=TEST_PARTICLE)
    j, e = y[:3], y[3:6]

    norm = np.sum(j * j, axis=0) + np.sum(e * e, axis=0)
    dot = np.sum(j * e, axis=0)
    E = np.array([total_energy(j[:, k], e[:, k], eps) for k in range(y.shape[1])])

    assert np.abs(norm - 1).max() < 1e-8
    assert np.abs(dot).max() < 1e-8
    assert np.abs(E - E[0]).max() < 1e-7


# ---------- back-reaction through System.integrate() ----------


def comparable_mass_triple():
    """L_in / L_out ~ 0.1 and an octupole, so the outer orbit visibly evolves."""
    msun = c.SOLAR_MASS
    inner = Orbit.from_elements(Body(1.0 * msun), Body(0.4 * msun), 5 * c.AU, 0.1, np.radians(80), 0.3, 0.0)
    outer = Orbit.from_elements(Body(1.4 * msun), Body(1.0 * msun), 60 * c.AU, 0.5, 0.0, 0.0, 0.0)
    return System([inner, outer])


@pytest.fixture(scope="module")
def backreaction_run():
    system = comparable_mass_triple()
    opts = PhysicsFlags(include_short_range=False, include_single_averaging=False)
    _, y = system.integrate(100.0, n_out=2000, opts=opts)
    return system, y


def test_integrate_passes_expected_parameters_to_rhs():
    system = comparable_mass_triple()
    inner, outer = system[0], system[1]
    ratio = inner.ang_momentum_circ() / outer.ang_momentum_circ()
    mu_oct = 0.6 / 1.4 * 5 / 60
    eps_sa_circ = (5 / 60) ** 1.5 * 1.0 / np.sqrt(1.4 * 2.4)
    tau = np.linspace(0.0, 5.0, 11)
    ref = solve_ivp(
        rhs, (0.0, 5.0), system.state(),
        args=(RhsParams(ratio, mu_oct, 0.75**1.5, *system.short_range_strengths(), eps_sa_circ),),
        method="DOP853", rtol=1e-10, atol=1e-12, t_eval=tau,
    )
    _, y = system.integrate(5.0, n_out=11)

    np.testing.assert_allclose(y, ref.y, atol=1e-9)


def test_backreaction_integration_conserves_total_angular_momentum(backreaction_run):
    system, y = backreaction_run
    L_total = system[0].ang_momentum_circ() * y[:3] + system[1].ang_momentum_circ() * y[6:9]
    drift = np.linalg.norm(L_total - L_total[:, [0]], axis=0).max()

    assert drift / np.linalg.norm(L_total[:, 0]) < 1e-10


def test_backreaction_integration_preserves_constraints(backreaction_run):
    _, y = backreaction_run
    for k in (0, 6):
        j, e = y[k : k + 3], y[k + 3 : k + 6]
        assert np.abs(np.sum(j * j, axis=0) + np.sum(e * e, axis=0) - 1).max() < 1e-8
        assert np.abs(np.sum(j * e, axis=0)).max() < 1e-8


def test_backreaction_integration_conserves_potential(backreaction_run):
    system, y = backreaction_run
    mu_oct = 0.6 / 1.4 * 5 / 60
    phi = np.array([potential(y[:, k], mu_oct) for k in range(y.shape[1])])

    assert np.abs(phi - phi[0]).max() / abs(phi[0]) < 1e-8


def test_backreaction_moves_outer_orbit(backreaction_run):
    _, y = backreaction_run
    ecc_out = np.linalg.norm(y[9:], axis=0)
    n_hat = y[6:9] / np.linalg.norm(y[6:9], axis=0)

    assert np.ptp(ecc_out) > 1e-2  # the octupole exchanges e_out
    assert np.arccos(np.clip(n_hat[:, 0] @ n_hat, -1, 1)).max() > 1e-2  # and the plane precesses


def test_quadrupole_backreaction_keeps_outer_eccentricity_constant():
    system = comparable_mass_triple()
    _, y = system.integrate(50.0, n_out=1000, opts=PhysicsFlags(include_octupole=False))
    ecc_out = np.linalg.norm(y[9:], axis=0)
    n_hat = y[6:9] / np.linalg.norm(y[6:9], axis=0)

    assert np.ptp(ecc_out) < 1e-10
    assert np.arccos(np.clip(n_hat[:, 0] @ n_hat, -1, 1)).max() > 1e-2  # outer orbit still moves


# ---------- short-range forces: GR + static tidal bulges ----------


def short_range_potential(e, eps_gr, eps_tide):
    """
    GR and tidal potentials of LML15 (eqs. 32 and 34), to be added to potential().
    potential() is minus the physical potential, so these are positive here.
    """
    e_e = e @ e
    jnorm = np.sqrt(1 - e_e)
    return eps_gr / jnorm + eps_tide / 15 * (1 + 3 * e_e + 3 / 8 * e_e**2) / jnorm**9


@pytest.mark.parametrize(
    "ecc, eps_gr, eps_tide, expected",
    [
        (0.6, 0.3, 0.0, 0.3 / 0.64),
        (0.6, 0.0, 0.02, 0.02 * (1 + 0.54 + 0.0162) / 0.64**5),
        (0.6, 0.3, 0.02, 0.3 / 0.64 + 0.02 * 1.5562 / 0.64**5),
        (0.0, 0.3, 0.02, 0.0),
    ],
)
def test_short_range_precession_rate(ecc, eps_gr, eps_tide, expected):
    # j along z, e along x: prograde precession moves e towards +y at rate omega_dot * e
    j, e = np.array([0.0, 0.0, np.sqrt(1 - ecc**2)]), np.array([ecc, 0.0, 0.0])

    np.testing.assert_allclose(
        short_range_inner(j, e, eps_gr, eps_tide), [0.0, expected * ecc, 0.0], rtol=1e-12
    )


@pytest.mark.parametrize("seed", range(20))
def test_short_range_only_rotates_e(seed):
    j, e = random_state(seed)
    de = short_range_inner(j, e, 0.3, 0.02)
    scale = np.linalg.norm(de)

    assert abs(de @ e) < 1e-13 * scale  # |e| fixed
    assert abs(de @ j) < 1e-13 * scale  # e stays perpendicular to j


def test_rhs_short_range_changes_only_e_in_and_ignores_outer_orbit():
    y = random_full_state(3)
    # A second state with the same inner orbit but a different outer one
    y_other = np.concatenate([y[:6], random_full_state(4)[6:]])
    expected = np.zeros(12)
    expected[3:6] = short_range_inner(y[:3], y[3:6], 0.3, 0.02)

    for state in (y, y_other):
        extra = rhs(0.0, state, RhsParams(0.2, 0.04, 0.6, 0.3, 0.02)) - rhs(0.0, state, RhsParams(0.2, 0.04, 0.6))
        np.testing.assert_allclose(extra, expected, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("eps_gr, eps_tide", [(0.3, 0.0), (0.0, 0.02), (0.3, 0.02)])
@pytest.mark.parametrize("seed", range(20))
def test_short_range_conserves_potential(seed, eps_gr, eps_tide):
    y, mu_oct = random_full_state(seed), 0.04
    if y[3:6] @ y[3:6] > 0.8:
        # The tidal term ~ 1/j^9 is too steep there for finite differences
        inner = Orbit.from_elements(Body(1.0), Body(1.0), 1.0, 0.8, 1.0, 0.3, 0.2)
        y[:6] = np.concatenate([inner.j, inner.e])
    dy = rhs(0.0, y, RhsParams(0.2, mu_oct, 1.0, eps_gr, eps_tide))
    grad = gradient(
        lambda x: potential(x, mu_oct) + short_range_potential(x[3:6], eps_gr, eps_tide),
        y, h=1e-6,
    )

    assert abs(grad @ dy) < 1e-8 * np.linalg.norm(grad) * np.linalg.norm(dy)


def tidal_triple(m1, m2, k_in, k_out):
    """comparison_triple() with bodies puffed up so that the tides are not negligible."""
    system = comparison_triple(m1, m2)
    inner = system[0]
    inner.body_in.R, inner.body_out.R = 0.2 * c.AU, 0.3 * c.AU
    inner.body_in.k, inner.body_out.k = k_in, k_out
    return system


@pytest.mark.parametrize("k_in, k_out", [(0.0, 0.0), (0.02, 0.0), (0.0, 0.3), (0.02, 0.3)])
def test_short_range_matches_evgeni_for_equal_masses(monkeypatch, k_in, k_out):
    # His tidal strengths lack the mass ratio m_other / m_i of LML15 eq. 35
    # (seculab_main.py lines 666-693), so the tides only agree when m1 = m2
    system = tidal_triple(0.6, 0.6, k_in, k_out)
    ours = short_range_inner(system[0].j, system[0].e, *system.short_range_strengths())
    evgeni = evgeni_rates(monkeypatch, system, True) - evgeni_rates(monkeypatch, system)

    np.testing.assert_allclose(ours, evgeni[3:6], rtol=1e-6)


def test_gr_matches_evgeni_for_unequal_masses(monkeypatch):
    system = comparison_triple(1.0, 0.3)
    ours = short_range_inner(system[0].j, system[0].e, *system.short_range_strengths())
    evgeni = evgeni_rates(monkeypatch, system, True) - evgeni_rates(monkeypatch, system)

    np.testing.assert_allclose(ours, evgeni[3:6], rtol=1e-6)


def test_include_short_range_flag_switches_forces_off():
    system = tidal_triple(1.0, 0.3, 0.02, 0.3)
    no_short_range = PhysicsFlags(include_short_range=False, include_single_averaging=False)
    _, y_off = system.integrate(5.0, n_out=11, opts=no_short_range)
    _, y_on = system.integrate(5.0, n_out=11, opts=NO_SINGLE_AVERAGING)
    inner, outer = system[0], system[1]
    ratio = inner.ang_momentum_circ() / outer.ang_momentum_circ()
    ref = solve_ivp(
        rhs, (0.0, 5.0), system.state(), args=(RhsParams(ratio, 0.7 / 1.3 * 3 / 40, 0.84**1.5),),
        method="DOP853", rtol=1e-10, atol=1e-12, t_eval=np.linspace(0.0, 5.0, 11),
    )

    np.testing.assert_allclose(y_off, ref.y, atol=1e-9)
    assert np.abs(y_on - y_off).max() > 1e-3


def test_integration_with_short_range_conserves_invariants():
    system = tidal_triple(1.0, 0.3, 0.02, 0.3)
    # potential() has torque strength 1 / |j_out|^3, whereas integrate() uses
    # |j_out,0|^3 / |j_out|^3, so eps is rescaled by |j_out,0|^3 = 0.84^1.5 to match
    eps = np.array(system.short_range_strengths()) / 0.84**1.5
    _, y = system.integrate(50.0, n_out=1000, opts=NO_SINGLE_AVERAGING)
    mu_oct = 0.7 / 1.3 * 3 / 40
    phi = np.array([potential(s, mu_oct) + short_range_potential(s[3:6], *eps) for s in y.T])
    L_total = system[0].ang_momentum_circ() * y[:3] + system[1].ang_momentum_circ() * y[6:9]
    drift = np.linalg.norm(L_total - L_total[:, [0]], axis=0).max()

    assert np.abs(phi - phi[0]).max() / abs(phi[0]) < 1e-7
    assert drift / np.linalg.norm(L_total[:, 0]) < 1e-10
    assert np.abs(np.sum(y[:6] ** 2, axis=0) - 1).max() < 1e-8


def test_gr_lowers_maximum_eccentricity_to_analytic_value():
    # LML15 eq. 50 with e_0 ~ 0 and no tides, for a quadrupole test particle:
    # eps_GR (1/j - 1) = 9/8 (e^2 / j^2) (j^2 - 5/3 cos^2 i_0), solved for j = j_min
    inc, eps_gr = np.radians(80), 0.3
    system = triple(1e-3, inc)
    sol = solve_ivp(
        rhs, (0.0, 60.0), system.state(), args=(RhsParams(0.0, 0.0, 1.0, eps_gr),),
        method="DOP853", rtol=1e-10, atol=1e-12, max_step=0.02,
    )
    ecc_max = np.linalg.norm(sol.y[3:6], axis=0).max()
    expected = brentq(
        lambda x: eps_gr * (1 / np.sqrt(1 - x**2) - 1)
        - 9 / 8 * x**2 / (1 - x**2) * (1 - x**2 - 5 / 3 * np.cos(inc) ** 2),
        0.5, 0.9999,
    )

    assert ecc_max == pytest.approx(expected, abs=1e-4)
    assert ecc_max < np.sqrt(1 - 5 / 3 * np.cos(inc) ** 2) - 1e-3


# ---------- single-averaging corrections (Luo, Katz & Dong 2016) ----------


def single_averaging_potential(j, e, n_hat, e_out, eps_sa):
    """Luo et al. (2016) eq. 39, with x along e_out and y along n_hat x e_out."""
    v_out = np.cross(n_hat, e_out)
    j_n, e_n, e_e = j @ n_hat, e @ n_hat, e @ e
    j_x, e_x, j_y, e_y = j @ e_out, e @ e_out, j @ v_out, e @ v_out
    circular = 27 / 64 * j_n * ((1 - j_n**2) / 3 + 8 * e_e - 5 * e_n**2)
    eccentric = 3 / 64 * (
        e_n * (10 * j_x * e_x - 50 * j_y * e_y)
        + j_n * (5 * j_x**2 - j_y**2 + 65 * e_x**2 + 35 * e_y**2)
    )
    return -eps_sa * (circular + eccentric)


def unpack_outer(y):
    """n_hat and e_out from the 12-vector state."""
    return y[6:9] / np.linalg.norm(y[6:9]), y[9:]


@pytest.mark.parametrize("seed", range(20))
def test_single_averaging_matches_luo_potential(seed):
    y = random_full_state(seed)
    n_hat, e_out = unpack_outer(y)
    grad = gradient(
        lambda x: single_averaging_potential(x[:3], x[3:], n_hat, e_out, 0.02), y[:6], h=1e-5
    )
    j, e, g_j, g_e = y[:3], y[3:6], grad[:3], grad[3:]
    dj, de = single_averaging_inner(j, e, n_hat, e_out, 0.02)

    # Milankovitch equations: dj = -(j x dPhi/dj + e x dPhi/de), de = -(j x dPhi/de + e x dPhi/dj)
    np.testing.assert_allclose(dj, -np.cross(j, g_j) - np.cross(e, g_e), atol=1e-9)
    np.testing.assert_allclose(de, -np.cross(j, g_e) - np.cross(e, g_j), atol=1e-9)


@pytest.mark.parametrize("seed", range(20))
def test_single_averaging_preserves_inner_constraints(seed):
    y = random_full_state(seed)
    j, e = y[:3], y[3:6]
    dj, de = single_averaging_inner(j, e, *unpack_outer(y), 0.02)

    assert j @ dj + e @ de == pytest.approx(0.0, abs=1e-15)  # |j|^2 + |e|^2
    assert dj @ e + j @ de == pytest.approx(0.0, abs=1e-15)  # j . e


@pytest.mark.parametrize("m1, m2", [(0.6, 0.6), (1.0, 0.3), (1.1, 0.007)])
def test_single_averaging_matches_evgeni(monkeypatch, m1, m2):
    system = comparison_triple(m1, m2)
    y = system.state()
    # comparison_triple(): a_in / a_out = 3 / 40, m_3 = 0.9, e_out = 0.4
    m_bin = m1 + m2
    eps_sa = (3 / 40) ** 1.5 * 0.9 / np.sqrt(m_bin * (m_bin + 0.9)) / 0.84**1.5
    ours = np.concatenate(single_averaging_inner(y[:3], y[3:6], *unpack_outer(y), eps_sa))
    evgeni = evgeni_rates(monkeypatch, system, single_averaging=True) - evgeni_rates(
        monkeypatch, system
    )

    np.testing.assert_allclose(ours, evgeni[:6], rtol=1e-9)
    np.testing.assert_array_equal(evgeni[6:], 0.0)  # he also corrects the inner orbit only


def test_single_averaging_circular_outer_orbit():
    # Axisymmetric when e_out = 0, so j_z is conserved, but the correction is not zero.
    # It must also be reached smoothly: the eccentric terms are ~ e_out^2, with no cutoff
    j, e = random_state(5)
    dj, de = single_averaging_inner(j, e, N_HAT, np.zeros(3), 0.02)
    dj_small, de_small = single_averaging_inner(j, e, N_HAT, np.array([1e-5, 0.0, 0.0]), 0.02)

    assert np.linalg.norm(dj) > 1e-4
    assert dj @ N_HAT == pytest.approx(0.0, abs=1e-15)
    np.testing.assert_allclose(dj_small, dj, atol=1e-10)
    np.testing.assert_allclose(de_small, de, atol=1e-10)


def test_rhs_single_averaging_acts_on_inner_orbit_only():
    # Its strength is s * eps_sa_circ / |j_out|^3 with s = jout0_cubed / |j_out|^3. The outer rates
    # must not change: there is no matching de_out, so dj_out alone would break its constraints
    y = random_full_state(3)
    n_hat, e_out = unpack_outer(y)
    jnorm_out = np.linalg.norm(y[6:9])
    args = (0.2, 0.04, 0.6, 0.3, 0.02)
    extra = rhs(0.0, y, RhsParams(*args, 0.05)) - rhs(0.0, y, RhsParams(*args))
    dj, de = single_averaging_inner(y[:3], y[3:6], n_hat, e_out, 0.05 / jnorm_out**3)

    np.testing.assert_allclose(
        extra[:6], 0.6 / jnorm_out**3 * np.concatenate([dj, de]), rtol=1e-9, atol=1e-13
    )
    np.testing.assert_array_equal(extra[6:], 0.0)


def test_single_averaging_integration_preserves_constraints_of_both_orbits():
    _, y = comparable_mass_triple().integrate(100.0, n_out=2000)
    for k in (0, 6):
        j, e = y[k : k + 3], y[k + 3 : k + 6]
        assert np.abs(np.sum(j * j, axis=0) + np.sum(e * e, axis=0) - 1).max() < 1e-8
        assert np.abs(np.sum(j * e, axis=0)).max() < 1e-8


def test_single_averaging_integration_conserves_potential():
    # With the outer orbit frozen, the full potential including the correction is conserved
    system = comparable_mass_triple()
    opts = PhysicsFlags(include_backreaction=False, include_short_range=False)
    _, y = system.integrate(50.0, n_out=1000, opts=opts)
    mu_oct = 0.6 / 1.4 * 5 / 60
    jout0_cubed = 0.75**1.5
    eps_sa = (5 / 60) ** 1.5 / np.sqrt(1.4 * 2.4) / jout0_cubed
    phi_sa = np.array(
        [single_averaging_potential(s[:3], s[3:6], *unpack_outer(s), eps_sa) for s in y.T]
    )
    # potential() is minus the physical potential, in units that contain 1 / |j_out|^3
    phi = np.array([potential(s, mu_oct) for s in y.T]) - phi_sa / jout0_cubed

    assert np.ptp(phi_sa) > 1e-3  # the correction takes part in the exchange
    assert np.abs(phi - phi[0]).max() / abs(phi[0]) < 1e-7


def test_include_single_averaging_flag_switches_correction_off():
    system = comparable_mass_triple()
    inner, outer = system[0], system[1]
    ratio = inner.ang_momentum_circ() / outer.ang_momentum_circ()
    ref = solve_ivp(
        rhs, (0.0, 5.0), system.state(),
        args=(RhsParams(ratio, 0.6 / 1.4 * 5 / 60, 0.75**1.5, *system.short_range_strengths()),),
        method="DOP853", rtol=1e-10, atol=1e-12, t_eval=np.linspace(0.0, 5.0, 11),
    )
    _, y_off = system.integrate(5.0, n_out=11, opts=NO_SINGLE_AVERAGING)
    _, y_on = system.integrate(5.0, n_out=11)

    np.testing.assert_allclose(y_off, ref.y, atol=1e-9)
    assert np.abs(y_on - y_off).max() > 1e-3


@pytest.mark.parametrize("e_out, inc", [(0.0, 1.2), (0.5, 1.2), (0.5, 1.9)])
def test_single_averaging_reproduces_explicit_outer_orbit(e_out, inc):
    """
    The reason for the correction: compare with equations averaged over the inner orbit only,
    which follow the outer body along its ellipse (Luo et al. 2016, eqs. 19-21; f is its true
    anomaly). Averaged over each outer orbit, that solution must match the corrected equations
    much better than the plain double-averaged ones.
    """
    eps_sa, n_f = 0.02, 64
    n_orbits = int(15 / (2 * np.pi * eps_sa))  # 15 t_K

    def explicit(f, y):
        j, e = y[:3], y[3:]
        r_hat = np.array([np.cos(f), np.sin(f), 0.0])
        weight = eps_sa * (1 + e_out * np.cos(f)) / 4
        g_j = weight * 6 * (j @ r_hat) * r_hat
        g_e = weight * (12 * e - 30 * (e @ r_hat) * r_hat)
        return -np.concatenate(
            [fast_cross(j, g_j) + fast_cross(e, g_e), fast_cross(j, g_e) + fast_cross(e, g_j)]
        )

    def averaged(tau, y, eps):
        dj_q, de_q = quadrupole_inner(y[:3], y[3:], N_HAT)
        dj_sa, de_sa = single_averaging_inner(
            y[:3], y[3:], N_HAT, np.array([e_out, 0.0, 0.0]), eps
        )
        return np.concatenate([dj_q + dj_sa, de_q + de_sa])

    start = Orbit.from_elements(Body(1.0), Body(1.0), 1.0, 0.2, inc, 0.7, 0.4)
    f = 2 * np.pi * np.arange(n_orbits * n_f) / n_f
    y = solve_ivp(
        explicit, (0.0, f[-1]), np.concatenate([start.j, start.e]),
        method="DOP853", rtol=1e-9, atol=1e-11, t_eval=f,
    ).y
    truth = y.reshape(6, n_orbits, n_f).mean(axis=2)
    tau = eps_sa * 2 * np.pi * np.arange(n_orbits)  # from the middle of the first orbit

    def error(eps):
        sol = solve_ivp(
            averaged, (0.0, tau[-1]), truth[:, 0], args=(eps,),
            method="DOP853", rtol=1e-10, atol=1e-12, t_eval=tau,
        )
        return np.linalg.norm(sol.y - truth, axis=0).max()

    assert error(0.0) > 0.5  # plain double averaging drifts out of phase
    assert error(eps_sa) < 0.1


# ---------- equilibrium tidal dissipation (Hut 1981; Fabrycky & Tremaine 2007) ----------


def test_pseudo_synchronous_spin_limits():
    assert pseudo_synchronous_spin(0.0) == 1.0  # synchronous on a circular orbit
    # At high e it tends to a fixed fraction of the angular velocity at pericentre,
    # n sqrt(1 + e) / (1 - e)^(3/2)
    ecc = 1 - 1e-9
    at_pericentre = np.sqrt(1 + ecc) / (1 - ecc) ** 1.5
    f1, f2 = 1 + 15 / 2 + 45 / 8 + 5 / 16, 1 + 3 + 3 / 8
    assert pseudo_synchronous_spin(ecc**2) / at_pericentre == pytest.approx(
        f1 / f2 / 4, rel=1e-6
    )


@pytest.mark.parametrize("ecc", [0.0, 0.1, 0.5, 0.9, 0.99])
def test_pseudo_synchronous_spin_has_no_torque(ecc):
    j, e = np.array([0.0, 0.0, np.sqrt(1 - ecc**2)]), np.array([ecc, 0.0, 0.0])
    dj, _ = tidal_dissipation_inner(j, e, pseudo_synchronous_spin(ecc**2), 1.0)
    dj_no_spin, _ = tidal_dissipation_inner(j, e, 0.0, 1.0)

    assert np.linalg.norm(dj) < 1e-13 * np.linalg.norm(dj_no_spin)


@pytest.mark.parametrize("spin", [0.0, 0.7, 3.0])
@pytest.mark.parametrize("ecc", [0.01, 0.3, 0.8, 0.95])
def test_dissipation_matches_hut(ecc, spin):
    # Hut (1981) eqs. 9-10, whose 3 (k/T) q (1 + q) (R/a)^8 is 1 / t_F
    x, rate = ecc**2, 0.3
    f1 = 1 + 31 / 2 * x + 255 / 8 * x**2 + 185 / 16 * x**3 + 25 / 64 * x**4
    f2 = 1 + 15 / 2 * x + 45 / 8 * x**2 + 5 / 16 * x**3
    f3 = 1 + 15 / 4 * x + 15 / 8 * x**2 + 5 / 64 * x**3
    f4 = 1 + 3 / 2 * x + 1 / 8 * x**2
    dlna = -2 * rate * (f1 / (1 - x) ** 7.5 - f2 * spin / (1 - x) ** 6)
    decc = -9 * rate * ecc * (f3 / (1 - x) ** 6.5 - 11 / 18 * f4 * spin / (1 - x) ** 5)

    j, e = np.array([0.0, 0.0, np.sqrt(1 - x)]), np.array([ecc, 0.0, 0.0])
    dj, de = tidal_dissipation_inner(j, e, spin, rate)

    # a = a_0 |j|^2 / (1 - e^2)
    assert de[0] == pytest.approx(decc, rel=1e-12)
    assert 2 * dj[2] / j[2] + 2 * ecc * de[0] / (1 - x) == pytest.approx(dlna, rel=1e-10)


def test_rhs_dissipation_acts_on_inner_orbit_only():
    y = random_full_state(3)
    args = (0.2, 0.04, 0.6, 0.3, 0.02, 0.05)
    extra = rhs(0.0, y, RhsParams(*args, 0.1)) - rhs(0.0, y, RhsParams(*args))
    spin = pseudo_synchronous_spin(y[3:6] @ y[3:6])
    expected = np.concatenate([*tidal_dissipation_inner(y[:3], y[3:6], spin, 0.1), np.zeros(6)])

    np.testing.assert_allclose(extra, expected, rtol=1e-9, atol=1e-11)
    np.testing.assert_array_equal(extra[6:], 0.0)


@pytest.mark.parametrize("alpha", [0.9, 0.3, 0.05])
def test_rhs_after_migration_matches_a_fresh_system(monkeypatch, alpha):
    """
    An orbit that has shrunk to alpha * a_0 must evolve exactly like one that starts there. This
    checks every power of alpha in rhs(). Only the units differ: t_K, and L_circ ~ sqrt(a).
    """

    def initial_rates(system):
        """dy/dt [1/s] with exactly the arguments that integrate() passes to rhs()."""
        captured = {}

        def fake_solver(fun, span, y0, args, **kwargs):
            captured["args"] = args
            raise StopIteration

        monkeypatch.setattr("seculab.bodies.solve_ivp", fake_solver)
        with pytest.raises(StopIteration):
            system.integrate(1.0)
        return lambda y: rhs(0.0, y, *captured["args"]) / system.kozai_timescale()

    def system_at(scale):
        # Constant time lag: Q ~ 1 / n ~ a^(3/2)
        system = tidal_triple(1.0, 0.3, 0.02, 0.3)
        system[0].a *= scale
        system[0].body_in.Q = 50.0 * scale**1.5
        system[0].body_out.Q = 20.0 * scale**1.5
        return system

    fresh = system_at(alpha)
    y_fresh = fresh.state()
    y_migrated = y_fresh.copy()
    y_migrated[:3] *= np.sqrt(alpha)

    expected = initial_rates(fresh)(y_fresh)
    expected[:3] *= np.sqrt(alpha)

    result = initial_rates(system_at(1.0))(y_migrated)
    for k in range(0, 12, 3):  # j_in, e_in, j_out, e_out differ in size
        scale = np.linalg.norm(expected[k : k + 3])
        assert scale > 0
        np.testing.assert_allclose(result[k : k + 3], expected[k : k + 3], atol=1e-10 * scale)


@pytest.mark.parametrize(
    "ecc, alpha, finished",
    [(0.005, 0.4, True), (0.02, 0.4, False), (0.005, 0.6, False), (0.9, 0.9, False)],
)
def test_migration_finished_condition(ecc, alpha, finished):
    # solve_ivp stops where the function crosses zero, so it must be negative only when both hold
    y = random_full_state(0)
    y[:6] = [0.0, 0.0, np.sqrt(alpha * (1 - ecc**2)), ecc, 0.0, 0.0]

    assert (migration_finished(0.0, y, RhsParams(0.0, 0.0, 1.0)) < 0) == finished


def coplanar_dissipating_triple():
    """
    Coplanar with a circular outer orbit: the quadrupole exerts no torque, so |j_in| only changes
    through the (vanishing) tidal torque. Q is scaled to give t_K / t_F = 1e-3.
    """
    star, planet = Body(1.0, R=1e-3, k=0.014, Q=1.0), Body(1e-3, R=1e-4, k=0.255, Q=1.0)
    inner = Orbit.from_elements(star, planet, 1.0, 0.8, 0.0, 0.3, 0.0)
    outer = Orbit.from_elements(Body(1.001), Body(1.0), 100.0, 0.0, 0.0, 0.0, 0.0)
    system = System([inner, outer])
    star.Q = planet.Q = system.tidal_dissipation_rate() / 1e-3
    assert system.tidal_dissipation_rate() == pytest.approx(1e-3)
    return system


def quadrupole_and_dissipation(include_tidal_dissipation):
    return PhysicsFlags(
        include_octupole=False,
        include_backreaction=False,
        include_short_range=False,
        include_single_averaging=False,
        include_tidal_dissipation=include_tidal_dissipation,
    )


def test_dissipation_circularises_at_constant_angular_momentum():
    system = coplanar_dissipating_triple()
    tau, y = system.integrate(100.0, n_out=20_000, opts=quadrupole_and_dissipation(True))
    ecc = np.linalg.norm(y[3:6], axis=0)
    a = system.inner_semimajor_axis(y)

    np.testing.assert_allclose(np.linalg.norm(y[:3], axis=0), 0.6, rtol=1e-9)
    assert (np.diff(ecc) < 0).all()
    assert (np.diff(a) < 0).all()
    # Stopped by migration_finished at e = 0.01, where a = a_0 (1 - e_0^2) / (1 - e^2)
    assert tau[-1] < 100.0
    assert ecc[-1] == pytest.approx(0.01, rel=0.05)
    assert a[-1] == pytest.approx(0.36, rel=1e-3)


def test_include_tidal_dissipation_flag_switches_dissipation_off():
    system = coplanar_dissipating_triple()
    tau, y = system.integrate(10.0, n_out=101, opts=quadrupole_and_dissipation(False))

    assert tau[-1] == 10.0
    np.testing.assert_allclose(system.inner_semimajor_axis(y), 1.0, rtol=1e-8)
    np.testing.assert_allclose(np.linalg.norm(y[3:6], axis=0), 0.8, rtol=1e-8)
