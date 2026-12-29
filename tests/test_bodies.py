# Note: this test file was written with the assistance of AI (Claude).

import numpy as np
import pytest

from seculab import constants as c
from seculab.bodies import Body, Orbit, System


def wrap(angle):
    """Map an angle to (-pi, pi], so 2*pi - 0.1 and -0.1 compare equal."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


# ---------- Orbit: round trip, elements -> vectors -> elements ----------


@pytest.mark.parametrize("seed", range(20))
def test_round_trip_random_orbit(seed):
    rng = np.random.default_rng(seed)
    ecc = rng.uniform(1e-3, 0.99)
    inc = rng.uniform(1e-3, np.pi - 1e-3)  # avoid exactly planar; tested separately
    omega, Omega = rng.uniform(-np.pi, np.pi, size=2)

    el = Orbit.from_elements(Body(1.0), Body(1.0), 1.0, ecc, inc, omega, Omega).to_elements()

    assert el.a == pytest.approx(1.0, abs=1e-12)
    assert el.ecc == pytest.approx(ecc, abs=1e-12)
    assert el.inc == pytest.approx(inc, abs=1e-12)
    assert wrap(el.omega - omega) == pytest.approx(0.0, abs=1e-12)
    assert wrap(el.Omega - Omega) == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("inc", [0.0, np.pi])
def test_round_trip_planar_orbit(inc):
    # No line of nodes: Omega is set to 0, and omega carries the pericentre direction
    el = Orbit.from_elements(Body(1.0), Body(1.0), 1.0, 0.3, inc, 0.7, 0.0).to_elements()

    assert el.inc == pytest.approx(inc, abs=1e-12)
    assert el.Omega == 0.0
    assert el.omega == pytest.approx(0.7, abs=1e-12)


def test_circular_orbit_round_trip():
    # omega is undefined for e = 0; only check the well-defined elements
    el = Orbit.from_elements(Body(1.0), Body(1.0), 1.0, 0.0, 0.8, 0.0, 1.2).to_elements()

    assert el.ecc == 0.0
    assert el.inc == pytest.approx(0.8, abs=1e-12)
    assert el.Omega == pytest.approx(1.2, abs=1e-12)


# ---------- Orbit: vectors built by from_elements ----------


def test_new_orbit_is_normalised():
    orbit = Orbit.from_elements(Body(1.0), Body(1.0), 1.0, 0.6, 1.0, 0.5, 2.0)

    assert orbit.j @ orbit.j + orbit.e @ orbit.e == pytest.approx(1.0, abs=1e-14)
    assert orbit.j @ orbit.e == pytest.approx(0.0, abs=1e-14)


def test_face_on_orbit_points_along_z():
    # i = 0, omega = 0, Omega = 0: j along +z, pericentre along +x
    orbit = Orbit.from_elements(Body(1.0), Body(1.0), 1.0, 0.5, 0.0, 0.0, 0.0)

    np.testing.assert_allclose(orbit.j, [0.0, 0.0, np.sqrt(1 - 0.25)], atol=1e-15)
    np.testing.assert_allclose(orbit.e, [0.5, 0.0, 0.0], atol=1e-15)


def test_parameters_are_stored():
    orbit = Orbit.from_elements(Body(2.0), Body(3.0), 4.0, 0.1, 0.2, 0.3, 0.4)

    assert (orbit.body_in.m, orbit.body_out.m, orbit.a) == (2.0, 3.0, 4.0)


# ---------- Orbit: validation in __post_init__ ----------


def test_accepts_lists_and_converts_to_arrays():
    orbit = Orbit(Body(1.0), Body(1.0), 1.0, j=[0, 0, 1], e=[0, 0, 0])

    assert isinstance(orbit.j, np.ndarray)
    assert isinstance(orbit.e, np.ndarray)
    assert orbit.j.dtype == np.float64
    assert orbit.e.dtype == np.float64


@pytest.mark.parametrize(
    "j, e",
    [
        ([0, 0, 1], [0.1, 0]),  # e too short
        ([0, 1], [0, 0, 0]),  # j too short
        ([0, 0, 1, 0], [0, 0, 0]),  # j too long
        ([[0, 0, 1]], [0, 0, 0]),  # j has the wrong number of dimensions
    ],
)
def test_rejects_wrong_shape(j, e):
    with pytest.raises(ValueError, match="3-vector"):
        Orbit(Body(1.0), Body(1.0), 1.0, j=j, e=e)


@pytest.mark.parametrize("ecc", [1.0, 1.5])
def test_rejects_unbound_eccentricity(ecc):
    with pytest.raises(ValueError, match="Eccentricity"):
        Orbit(Body(1.0), Body(1.0), 1.0, j=[0, 0, 0], e=[ecc, 0, 0])


def test_rejects_non_perpendicular_vectors():
    with pytest.raises(ValueError, match="perpendicular"):
        Orbit(Body(1.0), Body(1.0), 1.0, j=[0, 0, 0.8], e=[0, 0, 0.6])


def test_total_mass_and_mean_motion():
    earth = Orbit.from_elements(Body(c.SOLAR_MASS), Body(5.972e27), c.AU, 0.0167, 0.0, 0.0, 0.0)

    assert earth.total_mass() == c.SOLAR_MASS + 5.972e27
    assert 2 * np.pi / earth.mean_motion() == pytest.approx(365.25 * 86400, rel=1e-3)


def test_jnorm_cubed():
    orbit = Orbit.from_elements(Body(1.0), Body(1.0), 1.0, 0.6, 1.0, 0.5, 2.0)

    assert orbit.jnorm_cubed() == pytest.approx(0.8**3, rel=1e-14)


# ---------- System ----------


@pytest.fixture
def triple():
    inner = Orbit.from_elements(Body(1.0), Body(0.01), 5.0, 0.1, 1.5, 0.2, 0.3)
    outer = Orbit.from_elements(Body(1.01), Body(1.0), 1000.0, 0.5, 0.0, 0.0, 0.0)
    return inner, outer


def test_empty_system():
    assert len(System()) == 0


def test_add_and_index(triple):
    inner, outer = triple
    system = System()
    system.add(inner)
    system.add(outer)

    assert len(system) == 2
    assert system[0] is inner
    assert system[1] is outer


def test_systems_do_not_share_orbit_lists(triple):
    # Guards against a mutable default: each System needs its own list
    a, b = System(), System()
    a.add(triple[0])

    assert len(b) == 0


def test_state_layout(triple):
    inner, outer = triple
    system = System([inner, outer])
    y = system.state()

    assert y.shape == (12,)
    np.testing.assert_array_equal(y[0:3], inner.j)
    np.testing.assert_array_equal(y[3:6], inner.e)
    np.testing.assert_array_equal(y[6:9], outer.j)
    np.testing.assert_array_equal(y[9:12], outer.e)


def test_add_sorts_orbits_by_semimajor_axis(triple):
    inner, outer = triple
    system = System()
    system.add(outer)
    system.add(inner)

    assert system[0] is inner
    assert system[1] is outer


def test_constructor_sorts_orbits_by_semimajor_axis(triple):
    inner, outer = triple
    system = System([outer, inner])

    assert system[0] is inner
    assert system[1] is outer


def test_constructor_does_not_modify_callers_list(triple):
    inner, outer = triple
    orbits = [outer]
    system = System(orbits)
    system.add(inner)

    assert orbits == [outer]  # same order, nothing appended


# ---------- System: triple validation (_inner_outer) ----------


@pytest.mark.parametrize("n_orbits", [0, 1, 3])
def test_rejects_wrong_number_of_orbits(triple, n_orbits):
    inner, outer = triple
    far = Orbit.from_elements(Body(2.01), Body(1.0), 1e5, 0.1, 0.0, 0.0, 0.0)
    system = System([inner, outer, far][:n_orbits])

    with pytest.raises(ValueError, match="exactly 2"):
        system.kozai_timescale()
    with pytest.raises(ValueError, match="exactly 2"):
        system.integrate(1.0)


def test_rejects_inconsistent_masses(triple):
    inner, _ = triple
    wrong_outer = Orbit.from_elements(Body(5.0), Body(1.0), 1000.0, 0.5, 0.0, 0.0, 0.0)
    system = System([inner, wrong_outer])

    with pytest.raises(ValueError, match="mass"):
        system.kozai_timescale()
    with pytest.raises(ValueError, match="mass"):
        system.integrate(1.0)


# ---------- System: Kozai-Lidov timescale ----------


def hd80606(a_out_au=1000.0, e_out=0.5, m_comp_msun=1.1):
    """HD 80606 from Wu & Murray (2003), Table 1, in CGS."""
    m_star, m_planet = 1.1 * c.SOLAR_MASS, 7.8 * c.JUPITER_MASS
    inner = Orbit.from_elements(
        Body(m_star), Body(m_planet), 5 * c.AU, 0.1, np.radians(85.6), 0.0, 0.0
    )
    outer = Orbit.from_elements(
        Body(m_star + m_planet), Body(m_comp_msun * c.SOLAR_MASS), a_out_au * c.AU, e_out, 0, 0, 0
    )
    return System([inner, outer])


def test_kozai_timescale_hd80606():
    # Back of the envelope: P_in = 5^1.5 / sqrt(1.107) yr = 10.62 yr, so 1/n_in = 1.691 yr;
    # t_K = 1.691 yr * (1.107 / 1.1) * 200^3 * 0.75^1.5 = 8.84 Myr
    year = 3.156e7  # s
    assert hd80606().kozai_timescale() / year == pytest.approx(8.84e6, rel=2e-3)


def test_kozai_timescale_scalings():
    base = hd80606().kozai_timescale()

    # t_K ~ a_out^3, ~ (1 - e_out^2)^(3/2), ~ 1 / m_3
    assert hd80606(a_out_au=2000.0).kozai_timescale() == pytest.approx(8 * base)
    assert hd80606(e_out=0.0).kozai_timescale() == pytest.approx(base / 0.75**1.5)
    assert hd80606(m_comp_msun=2.2).kozai_timescale() == pytest.approx(base / 2)


# ---------- Orbit: circular angular momentum ----------


def test_ang_momentum_circ_earth():
    # Earth's orbital angular momentum is ~2.66e40 kg m^2/s = 2.66e47 g cm^2/s
    earth = Orbit.from_elements(Body(c.SOLAR_MASS), Body(5.972e27), c.AU, 0.0167, 0.0, 0.0, 0.0)

    assert earth.ang_momentum_circ() == pytest.approx(2.66e47, rel=5e-3)


def test_ang_momentum_circ_formula_and_scalings():
    orbit = Orbit.from_elements(Body(2.0), Body(0.5), 9.0, 0.3, 0.4, 0.0, 0.0)
    mu, m_tot = 2.0 * 0.5 / 2.5, 2.5

    assert orbit.ang_momentum_circ() == pytest.approx(mu * np.sqrt(c.G * m_tot * 9.0))
    # L ~ sqrt(a), and depends on the masses only, not on e
    wider = Orbit.from_elements(Body(2.0), Body(0.5), 36.0, 0.3, 0.4, 0.0, 0.0)
    circular = Orbit.from_elements(Body(2.0), Body(0.5), 9.0, 0.0, 0.4, 0.0, 0.0)
    assert wider.ang_momentum_circ() == pytest.approx(2 * orbit.ang_momentum_circ())
    assert circular.ang_momentum_circ() == pytest.approx(orbit.ang_momentum_circ())


def test_physical_angular_momentum_is_ang_momentum_circ_times_j():
    # |L| = mu sqrt(G M a (1 - e^2)) for a Keplerian orbit
    orbit = Orbit.from_elements(Body(2.0), Body(0.5), 9.0, 0.6, 0.4, 0.0, 0.0)
    L_kepler = 0.4 * np.sqrt(c.G * 2.5 * 9.0 * (1 - 0.6**2))

    assert orbit.ang_momentum_circ() * np.linalg.norm(orbit.j) == pytest.approx(L_kepler)


# ---------- Short-range forces: parameters and strengths ----------


def test_tidal_parameters_are_stored_and_default_to_no_tides():
    plain = Body(2.0)
    tidal = Body(2.0, R=1.0, k=0.1, Q=1e6)
    orbit = Orbit.from_elements(tidal, plain, 9.0, 0.3, 0.4, 0.0, 0.0)

    assert (plain.R, plain.k, plain.Q) == (0.0, 0.0, np.inf)
    assert (tidal.R, tidal.k, tidal.Q) == (1.0, 0.1, 1e6)
    assert orbit.body_in is tidal
    assert orbit.body_out is plain


@pytest.mark.parametrize("k_in, k_out", [(0.0, 0.0), (0.014, 0.0), (0.0, 0.255), (0.014, 0.255)])
def test_short_range_strengths_match_lml15(k_in, k_out):
    # LML15 eqs. 33 and 35. Each tide carries m_other / m_deformed
    system = hd80606()
    inner = system[0]
    inner.body_in.R, inner.body_out.R = c.SOLAR_RADIUS, c.JUPITER_RADIUS
    inner.body_in.k, inner.body_out.k = k_in, k_out
    m1, m2, m3 = 1.1 * c.SOLAR_MASS, 7.8 * c.JUPITER_MASS, 1.1 * c.SOLAR_MASS
    a1, a2 = 5 * c.AU, 1000 * c.AU
    outer = a2**3 * 0.75**1.5 / m3

    gr = 3 * c.G * (m1 + m2) ** 2 * outer / (a1**4 * c.C**2)
    star = 15 * (m2 / m1) * (m1 + m2) * outer * k_in * c.SOLAR_RADIUS**5 / a1**8
    planet = 15 * (m1 / m2) * (m1 + m2) * outer * k_out * c.JUPITER_RADIUS**5 / a1**8

    eps_gr, eps_tide = system.short_range_strengths()
    assert eps_gr == pytest.approx(gr, rel=1e-12)
    assert eps_tide == pytest.approx(star + planet, rel=1e-12, abs=0.0)


def test_gr_strength_gives_mercury_precession():
    # The physical rate eps_GR / (t_K (1 - e^2)) must be 43 arcsec per century
    mercury = Orbit.from_elements(Body(c.SOLAR_MASS), Body(3.3e26), 0.3871 * c.AU, 0.2056, 0.0, 0.0, 0.0)
    outer = Orbit.from_elements(Body(c.SOLAR_MASS + 3.3e26), Body(1e30), 5 * c.AU, 0.0, 0.0, 0.0, 0.0)
    system = System([mercury, outer])
    eps_gr, _ = system.short_range_strengths()
    rate = eps_gr / (system.kozai_timescale() * (1 - 0.2056**2))  # rad/s

    assert np.degrees(rate * c.MYR / 1e4) * 3600 == pytest.approx(43.0, rel=5e-3)


# ---------- System: quantities derived from the integrated state ----------


@pytest.mark.parametrize("inc", [0.0, 0.7, np.pi / 2, 2.5, np.pi])
def test_mutual_inclination_is_relative_to_the_outer_orbit(inc):
    # Both orbits share a line of nodes, so the mutual inclination is the difference of the two
    inner = Orbit.from_elements(Body(1.0), Body(0.01), 5.0, 0.3, 0.4 + inc, 0.2, 1.1)
    outer = Orbit.from_elements(Body(1.01), Body(1.0), 1000.0, 0.5, 0.4, 2.0, 1.1)
    system = System([inner, outer])

    # arccos is only good to ~1e-8 at 0 and pi
    assert system.mutual_inclination(system.state()) == pytest.approx(inc, abs=5e-8)


def test_mutual_inclination_clips_rounding_errors():
    # Parallel vectors whose normalised dot product can round to just above 1
    rng = np.random.default_rng(0)
    j = rng.normal(size=(3, 1000))
    y = np.concatenate([j, np.zeros_like(j), 0.3 * j, np.zeros_like(j)])

    assert np.isfinite(System().mutual_inclination(y)).all()


def test_derived_quantities_after_migration(triple):
    # j_in is in units of the initial circular angular momentum, so shrinking the orbit to
    # alpha * a_0 at fixed e multiplies it by sqrt(alpha). The inclination must not notice
    system = System(list(triple))
    y0 = system.state()
    alpha = np.array([1.0, 0.5, 0.01])
    y = np.tile(y0[:, None], (1, 3))
    y[:3] *= np.sqrt(alpha)

    np.testing.assert_allclose(system.inner_semimajor_axis(y), 5.0 * alpha, rtol=1e-13)
    np.testing.assert_allclose(system.mutual_inclination(y), 1.5, rtol=1e-13)


# ---------- Tidal dissipation: strength ----------


def tidal_hd80606(Q_star, Q_planet):
    system = hd80606()
    star, planet = system[0].body_in, system[0].body_out
    star.R, star.k, star.Q = c.SOLAR_RADIUS, 0.014, Q_star
    planet.R, planet.k, planet.Q = c.JUPITER_RADIUS, 0.255, Q_planet
    return system


@pytest.mark.parametrize("Q_star, Q_planet", [(1e6, np.inf), (np.inf, 3e5), (1e6, 3e5)])
def test_tidal_dissipation_rate_matches_fabrycky_tremaine(Q_star, Q_planet):
    # The long way round, through the viscous time (FT07 eqs. A9 and A10)
    system = tidal_hd80606(Q_star, Q_planet)
    a = 5 * c.AU
    m1, m2 = 1.1 * c.SOLAR_MASS, 7.8 * c.JUPITER_MASS
    n = np.sqrt(c.G * (m1 + m2) / a**3)

    def friction_rate(m, m_other, R, k, Q):
        t_visc = 3 / 4 * Q * n * (1 + 2 * k) ** 2 / k * R**3 / (c.G * m)
        t_friction = (
            t_visc / 9 * (a / R) ** 8 * m**2 / ((m + m_other) * m_other) / (1 + 2 * k) ** 2
        )
        return 1 / t_friction

    expected = system.kozai_timescale() * (
        friction_rate(m1, m2, c.SOLAR_RADIUS, 0.014, Q_star)
        + friction_rate(m2, m1, c.JUPITER_RADIUS, 0.255, Q_planet)
    )

    assert system.tidal_dissipation_rate() == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_no_dissipation_by_default():
    # Neither a body without tidal parameters nor one with only R and k dissipates
    assert hd80606().tidal_dissipation_rate() == 0.0
    assert tidal_hd80606(np.inf, np.inf).tidal_dissipation_rate() == 0.0
