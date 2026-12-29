import matplotlib.pyplot as plt  # noqa: I001
import numpy as np
import scienceplots  # noqa: F401

from seculab.bodies import Body, Orbit, System, PhysicsFlags
import seculab.constants as c
from seculab.plotting import save_figure

plt.style.use(["science", "grid"])
# Match the 11pt body text of the progress reports
plt.rcParams["font.size"] = 11

"""
IMPLEMENTATION PLAN:
- [x] Simplest version of the problem: quadrupole, test particle Kozai-Lidov
- [x] Used a profiler and identified np.cross() as a potential bottleneck - consider rewriting in Numba later
- [ ] Replicate Wu and Murray 2003 -- but implement full dissipation (petrovich 2015)

REMAINING PHYSICS TO MATCH EVGENI'S HD 80606 RUN (flags as set in evgeni/HD80606.py):
- [x] Quadrupole + octupole, with back-reaction on the outer orbit
- [x] Conservative short-range forces on e_in: 1PN GR + tidal bulges of both bodies
      (LML15; Evgeni caps each eps at 10). Needs radii R and apsidal constants k.
- [x] Single-averaging corrections, circular + eccentric (e_out >= 0.02) terms
      (Luo, Katz & Dong 2016; Haim & Katz 2018). Evgeni applies them to the inner orbit only.
- [x] Equilibrium tidal dissipation with pseudo-synchronous spins (Hut 1981; Petrovich 2015).
      |j|^2 + |e|^2 = 1 no longer holds, a = a_0 |j|^2 / (1 - e^2),
      and dj_out must use only the interaction torques. Evgeni's pseudo-sync line
      (seculab_main.py:738) has `//` (floor division) where `/` is meant.
- [/] Stopping conditions (solve_ivp events): pericentre < 0.01 au, a < 0.05 au,
      Peters GW time short, and e < 0.01 with a < a_0 / 2 ("migration finished")
- (off in that run: GW emission, dynamical tides f_dyn = 0, Galactic tide, 3+1 quadruples, stellar evolution)
"""


def main():
    # HD 80606: star + planet (inner), orbited by a stellar companion (outer)
    star = Body(m=1.1 * c.SOLAR_MASS, R=c.SOLAR_RADIUS, k=0.014, Q=1e6)
    planet = Body(m=7.8 * c.JUPITER_MASS, R=c.JUPITER_RADIUS, k=0.255, Q=3e5)
    companion = Body(m=1.1 * c.SOLAR_MASS)

    inner = Orbit.from_elements(
        star,
        planet,
        5 * c.AU,
        ecc=0.1,
        inc=np.radians(85.6),
    )
    outer = Orbit.from_elements(
        Body(star.m + planet.m),
        companion,
        1000 * c.AU,
        ecc=0.5,
        inc=0.0,
    )
    system = System([inner, outer])

    # Define flags to enable/disable
    opts = PhysicsFlags()  # e.g. include_tidal_dissipation=False

    # Main integration call
    tau, y = system.integrate(tau_end=50.0, opts=opts)

    # Convert time to megayears
    t_myr = tau * system.kozai_timescale() / c.MYR

    # Quantities to plot
    ecc = np.linalg.norm(y[3:6], axis=0)
    inc = np.degrees(system.mutual_inclination(y))
    a_in = system.inner_semimajor_axis(y) / c.AU

    # ---
    # Plotting
    # ---

    settings = f"{system.orbits}, {opts}"  # stored in the metadata of each figure

    # Inner eccentricity and inclination against time
    fig, (ax_e, ax_i) = plt.subplots(
        2, 1, sharex=True, figsize=(6.2, 4.2)
    )  # fits the 6.27 in A4 text width
    ax_e.plot(t_myr, ecc)
    ax_e.set_ylabel("$e$")
    ax_i.plot(t_myr, inc)
    ax_i.set_ylabel("$i$ [deg]")
    ax_i.set_xlabel("$t$ [Myr]")
    fig.tight_layout()
    save_figure(fig, "hd80606", "e_inc", settings)

    # Inner semimajor axis against time
    fig, ax = plt.subplots(1, 1, figsize=(6.2, 4.2))
    ax.plot(t_myr, a_in)
    ax.set_xlabel("$t$ [Myr]")
    ax.set_ylabel("$a$ [AU]")
    fig.tight_layout()
    save_figure(fig, "hd80606", "a_in", settings)

    # ---
    # End plotting
    # ---


if __name__ == "__main__":
    main()
