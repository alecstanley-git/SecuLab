from dataclasses import dataclass, field
from typing import NamedTuple, Self

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from seculab.constants import G, C
from seculab.secular import rhs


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


@dataclass
class Orbit:
    """A single Keplerian orbit in a hierarchical system.

    `j` and `e` are dimensionless, normalised so that |j|^2 + |e|^2 = 1.
    """

    # Orbit parameters - not integrated
    m_in: float  # mass of inner body / inner binary
    m_out: float  # mass of the companion
    a: float  # semi-major axis

    # STATE VECTORS: Each orbit is defined by these two 3-vectors
    j: NDArray[np.float64]  # dimensionless angular momentum vector, |j| = sqrt(1 - e^2)
    e: NDArray[np.float64]  # eccentricity vector

    R_in: float = 0.0  # radii [cm]
    R_out: float = 0.0
    k_in: float = 0.0  # apsidal motion constants (half the Love number)
    k_out: float = 0.0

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
        if not 0 <= np.linalg.norm(self.e) < 1:
            raise ValueError("Eccentricity must be in [0,1) for a bound orbit.")

        # Check j and e are initially set to be perpendicular, down to a high precision (due to machine precision limits) (required)
        if abs(self.j @ self.e) > 1e-10:
            raise ValueError("j and e must be perpendicular")

    @classmethod
    def from_elements(
        cls,
        m_in: float,
        m_out: float,
        a: float,
        ecc: float,
        inc: float,
        omega: float,
        Omega: float,
        R_in: float = 0.0,
        R_out: float = 0.0,
        k_in: float = 0.0,
        k_out: float = 0.0,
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
        return cls(m_in, m_out, a, j, e, R_in, R_out, k_in, k_out)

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

    def ang_momentum_circ(self) -> float:
        """
        Get the angular momentum of a circular orbit with this semimajor axis.
        Then the physical angular momentum is j * ang_momentum_circ.
        """
        m_tot = self.m_in + self.m_out
        mu = self.m_in * self.m_out / m_tot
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

        m_bin = inner.m_in + inner.m_out
        m_3 = outer.m_out
        ecc_out = np.linalg.norm(outer.e)

        n_in = np.sqrt(G * m_bin / inner.a**3)

        return (
            (1 / n_in)
            * m_bin
            / m_3
            * (outer.a / inner.a) ** 3
            * (1 - ecc_out**2) ** 1.5
        )

    def short_range_strengths(self) -> tuple[float, float]:
        """
        Precession rates in units of 1/t_K
        """
        inner, _ = self._inner_outer()
        m_bin = inner.m_in + inner.m_out
        n_in = np.sqrt(G * m_bin / inner.a**3)
        t_k = self.kozai_timescale()

        eps_gr = t_k * 3 * n_in * G * m_bin / (inner.a * C**2)
        eps_tide = (
            t_k
            * 15
            * n_in
            * (
                inner.k_in * inner.m_out / inner.m_in * (inner.R_in / inner.a) ** 5
                + inner.k_out * inner.m_in / inner.m_out * (inner.R_out / inner.a) ** 5
            )
        )
        return eps_gr, eps_tide

    def _inner_outer(self) -> tuple[Orbit, Orbit]:
        """
        A check to verify the physicality of the system, called right before integration.
        Checks that there are two orbits, an inner and outer,
        and also that the inner mass of the outer orbit equals the total inner orbit's mass
        """
        if len(self) != 2:
            raise ValueError(f"Needs exactly 2 orbits (a triple), but got {len(self)}.")

        inner, outer = self.orbits

        if not np.isclose(outer.m_in, inner.m_in + inner.m_out, rtol=1e-12):
            raise ValueError("outer.m_in must equal the inner binary's total mass.")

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

        mass_factor = (inner.m_in - inner.m_out) / (inner.m_in + inner.m_out)
        mu_oct = mass_factor * inner.a / outer.a if opts.include_octupole else 0.0

        # Compute the initial outer-orbit factor for t_K
        ecc_out = np.linalg.norm(outer.e)
        jout0_cubed = (1 - ecc_out**2) ** 1.5

        eps_gr, eps_tide = (
            self.short_range_strengths() if opts.include_short_range else (0.0, 0.0)
        )

        # --- end repeated calcs ---

        # The initial condition is whatever state the orbit is currently in
        y0 = self.state()

        sol = solve_ivp(
            rhs,
            (0.0, tau_end),
            y0,
            args=(ang_momentum_ratio, mu_oct, jout0_cubed, eps_gr, eps_tide),
            method="DOP853",
            rtol=1e-10,
            atol=1e-12,
            t_eval=np.linspace(0.0, tau_end, n_out),
        )

        if not sol.success:
            raise RuntimeError(sol.message)

        return sol.t, sol.y
