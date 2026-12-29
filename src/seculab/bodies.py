from dataclasses import dataclass, field
from typing import NamedTuple, Self

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from seculab.constants import C, G
from seculab.secular import RhsParams, migration_finished, rhs


class Elements(NamedTuple):
    a: float  # current semimajor axis
    ecc: float
    inc: float  # radians, [0, pi]
    omega: float  # argument of pericentre, radians
    Omega: float  # longitude of ascending node, radians


@dataclass
class PhysicsFlags:
    include_octupole: bool = True
    include_backreaction: bool = True
    include_short_range: bool = True
    include_single_averaging: bool = True
    include_tidal_dissipation: bool = True


@dataclass
class Body:
    m: float  # mass [g]
    R: float = 0.0  # radius [cm]
    k: float = 0.0  # apsidal motion constant (half the Love number)
    Q: float = np.inf  # defined at the initial mean motion


@dataclass
class Orbit:
    """
    A single Keplerian orbit in a hierarchical system.

    `j` and `e` are dimensionless, normalised so that |j|^2 + |e|^2 = 1.
    """

    # Orbit parameters - not integrated
    body_in: Body  # inner body / inner binary
    body_out: Body  # the companion
    a: float  # semi-major axis

    # STATE VECTORS: Each orbit is defined by these two 3-vectors
    j: NDArray[np.float64]  # dimensionless angular momentum vector, |j| = sqrt(1 - e^2)
    e: NDArray[np.float64]  # eccentricity vector

    def __post_init__(self) -> None:
        """
        Runs every time a new orbit is created;
        Validate physicality of inputs;
        Validate that the state vectors are 3-vectors;

        Note:   this only checks once when orbit is created.
                if class value is edited in place after creation, will not throw error.
        """

        # Ensure elements are floats, allows us to pass in tuples too
        self.j = np.asarray(self.j, dtype=np.float64)
        self.e = np.asarray(self.e, dtype=np.float64)

        # Validate size
        for name, vec in (("j", self.j), ("e", self.e)):
            if vec.shape != (3,):
                raise ValueError(f"{name} must be a 3-vector. Got shape {vec.shape}.")

        # Bound eccentricity to [0, 1)
        if not np.linalg.norm(self.e) < 1:
            raise ValueError("Eccentricity must be in [0,1) for a bound orbit.")

        # Check j and e are initially set to be perpendicular, down to a high precision (due to machine precision limits) (required)
        if abs(self.j @ self.e) > 1e-10:
            raise ValueError("j and e must be perpendicular")

    @classmethod
    def from_elements(
        cls,
        body_in: Body,
        body_out: Body,
        a: float,
        ecc: float,
        inc: float,
        omega: float = 0.0,
        Omega: float = 0.0,
    ) -> Self:
        """Build an orbit from orbital elements (angles in radians)."""
        jmag = np.sqrt(1.0 - ecc**2)
        j = jmag * np.array(
            [
                np.sin(inc) * np.sin(Omega),
                -np.sin(inc) * np.cos(Omega),
                np.cos(inc),
            ]
        )
        e = ecc * np.array(
            [
                np.cos(omega) * np.cos(Omega)
                - np.sin(omega) * np.cos(inc) * np.sin(Omega),
                np.cos(omega) * np.sin(Omega)
                + np.sin(omega) * np.cos(inc) * np.cos(Omega),
                np.sin(omega) * np.sin(inc),
            ]
        )
        return cls(body_in, body_out, a, j, e)

    def to_elements(self) -> Elements:
        """Recover the orbital elements from the orbit state vectors"""
        ecc = np.linalg.norm(self.e)
        jnorm = np.linalg.norm(self.j)
        jhat = self.j / jnorm

        # Without dissipation the returned semimajor axis is unchanged
        a = self.a * jnorm**2 / (1.0 - ecc**2)
        inc = np.arccos(np.clip(jhat[2], -1.0, 1.0))

        node = np.array(
            [-jhat[1], jhat[0], 0.0]
        )  # [0,0,1] cross with jhat, has length sin(inc)
        if np.linalg.norm(node) < 1e-12:
            # Planar orbit, no line of nodes
            Omega = 0.0
            omega = np.arctan2(np.sign(jhat[2]) * self.e[1], self.e[0])
        else:
            Omega = np.arctan2(jhat[0], -jhat[1])
            omega = np.arctan2(self.e[2], node @ self.e)

        return Elements(float(a), float(ecc), float(inc), float(omega), float(Omega))

    def total_mass(self) -> float:
        """Total mass [g] of the two bodies"""
        return self.body_in.m + self.body_out.m

    def mean_motion(self) -> float:
        """Mean motion [rad/s] at this semimajor axis"""
        return np.sqrt(G * self.total_mass() / self.a**3)

    def jnorm_cubed(self) -> float:
        """|j|^3 = (1 - e^2)^(3/2)"""
        return float(1 - np.linalg.norm(self.e) ** 2) ** 1.5

    def ang_momentum_circ(self) -> float:
        """
        Get the angular momentum of a circular orbit with this semimajor axis.
        Then the physical angular momentum is j * ang_momentum_circ.
        """
        m_tot = self.total_mass()
        mu = self.body_in.m * self.body_out.m / m_tot
        return mu * np.sqrt(G * m_tot * self.a)


@dataclass
class System:
    """A hierarchical system, ordered from the innermost orbit outwards."""

    orbits: list[Orbit] = field(default_factory=list)

    def __post_init__(self) -> None:
        """
        add() always orders the orbits, but a directly built
        System skips add() so need to reorder orbits
        here as well just to make sure
        """
        self.orbits = sorted(self.orbits, key=lambda o: o.a)

    def add(self, orbit: Orbit) -> None:
        self.orbits.append(orbit)

        # Ensure the list is ordered by ascending semimajor axis
        self.orbits.sort(key=lambda o: o.a)

    def __getitem__(self, i: int) -> Orbit:
        return self.orbits[i]

    def __len__(self) -> int:
        return len(self.orbits)

    def state(self) -> NDArray[np.float64]:
        """Flatten into the integrator's y = [j_0, e_0, j_1, e_1, ...]."""
        return np.concatenate([np.concatenate([o.j, o.e]) for o in self.orbits])

    def kozai_timescale(self) -> float:
        """Quadrupole secular timescale t_K [s], evaluated only at the initial state e_out to define tau"""
        inner, outer = self._inner_outer()

        return (
            (1 / inner.mean_motion())
            * inner.total_mass()
            / outer.body_out.m
            * (outer.a / inner.a) ** 3
            * outer.jnorm_cubed()
        )

    def short_range_strengths(self) -> tuple[float, float]:
        """
        Precession rates in units of 1/t_K
        """
        inner, _ = self._inner_outer()
        b_in, b_out = inner.body_in, inner.body_out
        n_in = inner.mean_motion()
        t_k = self.kozai_timescale()

        eps_gr = t_k * 3 * n_in * G * inner.total_mass() / (inner.a * C**2)
        eps_tide = (
            t_k
            * 15
            * n_in
            * (
                b_in.k * b_out.m / b_in.m * (b_in.R / inner.a) ** 5
                + b_out.k * b_in.m / b_out.m * (b_out.R / inner.a) ** 5
            )
        )
        return eps_gr, eps_tide

    def tidal_dissipation_rate(self) -> float:
        """
        t_K / t_F at the initial a_in summed over both bodies.
        Q is defined at the initial mean motion
        """

        inner, _ = self._inner_outer()
        b_in, b_out = inner.body_in, inner.body_out

        return (
            self.kozai_timescale()
            * 12
            * inner.mean_motion()
            * (
                b_in.k / b_in.Q * b_out.m / b_in.m * (b_in.R / inner.a) ** 5
                + b_out.k / b_out.Q * b_in.m / b_out.m * (b_out.R / inner.a) ** 5
            )
        )

    def inner_semimajor_axis(self, y: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Inner semimajor axis [cm] from the integrated state
        """

        j_in, e_in = y[:3], y[3:6]
        return self[0].a * np.sum(j_in**2, axis=0) / (1 - np.sum(e_in**2, axis=0))

    def mutual_inclination(self, y: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Angle [rad] between the two orbit normals from the integrated state
        """

        j_in, j_out = y[:3], y[6:9]
        cos_inc = np.sum(j_in * j_out, axis=0) / (
            np.linalg.norm(j_in, axis=0) * np.linalg.norm(j_out, axis=0)
        )
        return np.arccos(np.clip(cos_inc, -1.0, 1.0))

    def _inner_outer(self) -> tuple[Orbit, Orbit]:
        """
        A check to verify the physicality of the system, called right before integration.
        Checks that there are two orbits, an inner and outer,
        and also that the inner mass of the outer orbit equals the total inner orbit's mass
        """
        if len(self) != 2:
            raise ValueError(f"Needs exactly 2 orbits (a triple), but got {len(self)}.")

        inner, outer = self.orbits

        if not np.isclose(outer.body_in.m, inner.total_mass(), rtol=1e-12):
            raise ValueError(
                "outer.body_in.m must equal the inner binary's total mass."
            )

        return inner, outer

    def integrate(
        self, tau_end: float, n_out: int = 20_000, opts: PhysicsFlags | None = None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Main integration call and additional repeated calculations
        inputs:
        - tau_end: length of integration in units of tau
        - n_out: resolution of output data (number of points)
        - opts: a list of booleans defining which physics to include, default if not provided
        """

        # Get the default physics flags if none are provided
        if opts is None:
            opts = PhysicsFlags()

        # Fetch the ordered orbits
        inner, outer = self._inner_outer()

        # Repeated calculations are done here and passed into the solver as parameters, to avoid
        # wasteful computation time for no reason
        # --- start repeated calcs ---

        ang_momentum_ratio = (
            inner.ang_momentum_circ() / outer.ang_momentum_circ()
            if opts.include_backreaction
            else 0.0
        )

        mass_factor = (inner.body_in.m - inner.body_out.m) / inner.total_mass()
        mu_oct = mass_factor * inner.a / outer.a if opts.include_octupole else 0.0

        eps_gr, eps_tide = (
            self.short_range_strengths() if opts.include_short_range else (0.0, 0.0)
        )

        eps_sa_circ = (
            (inner.a / outer.a) ** 1.5
            * outer.body_out.m
            / np.sqrt(outer.body_in.m * outer.total_mass())
            if opts.include_single_averaging
            else 0.0
        )

        tidal_rate = (
            self.tidal_dissipation_rate() if opts.include_tidal_dissipation else 0.0
        )

        params = RhsParams(
            ang_momentum_ratio=ang_momentum_ratio,
            mu_oct=mu_oct,
            jout0_cubed=outer.jnorm_cubed(),
            eps_gr=eps_gr,
            eps_tide=eps_tide,
            eps_sa_circ=eps_sa_circ,
            tidal_rate=tidal_rate,
        )

        # --- end repeated calcs ---

        # The initial condition is whatever state the orbit is currently in
        y0 = self.state()

        sol = solve_ivp(
            rhs,
            (0.0, tau_end),
            y0,
            args=(params,),
            method="DOP853",
            rtol=1e-10,
            atol=1e-12,
            t_eval=np.linspace(0.0, tau_end, n_out),
            events=migration_finished,
        )

        if not sol.success:
            raise RuntimeError(sol.message)

        return sol.t, sol.y
