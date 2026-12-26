import matplotlib.pyplot as plt
import numpy as np
import scienceplots

from seculab.bodies import Orbit, System
import seculab.constants as c

plt.style.use(["science", "grid"])
# Match the 11pt body text of the progress reports
plt.rcParams["font.size"] = 11

"""
IMPLEMENTATION PLAN:
- [x] Simplest version of the problem: quadrupole, test particle Kozai-Lidov
- [ ] Used a profiler and identified np.cross() as a potential bottleneck - consider rewriting in Numba later
- [ ] Replicate Wu and Murray 2003 -- but implement full dissipation (petrovich 2015)
"""


def main():
    # HD 80606: star + planet (ininer), orbited by a stellar companion (outer)
    m_star, m_planet, m_comp = (
        1.1 * c.SOLAR_MASS,
        7.8 * c.JUPITER_MASS,
        1.1 * c.SOLAR_MASS,
    )

    system = System()
    system.add(
        Orbit.from_elements(
            m_star,
            m_planet,
            5 * c.AU,
            ecc=0.1,
            inc=np.radians(85.6),
            omega=0.0,
            Omega=0.0,
        )
    )
    system.add(
        Orbit.from_elements(
            m_star + m_planet,
            m_comp,
            1000 * c.AU,
            ecc=0.5,
            inc=0.0,
            omega=0.0,
            Omega=0.0,
        )
    )

    # Main integration call
    tau, y = system.integrate(tau_end=50.0)

    # Convert time to megayears
    t_myr = tau * system.kozai_timescale() / c.MYR

    # Unpack the integrated state
    j_in, e_in = y[:3], y[3:6]
    j_out = y[6:9]
    ecc = np.linalg.norm(e_in, axis=0)

    # Mutual inclination, angle between inner j and outer orbit's normal
    n_hat = j_out / np.linalg.norm(j_out, axis=0)
    inc = np.degrees(
        np.arccos(np.sum(n_hat * j_in, axis=0) / np.linalg.norm(j_in, axis=0))
    )

    # Plotting
    fig, (ax_e, ax_i) = plt.subplots(
        2, 1, sharex=True, figsize=(6.2, 4.2)
    )  # fits the 6.27 in A4 text width
    ax_e.plot(t_myr, ecc)
    ax_e.set_ylabel("$e$")
    ax_i.plot(t_myr, inc)
    ax_i.set_ylabel("$i$ [deg]")
    ax_i.set_xlabel("$t$ [Myr]")
    fig.tight_layout()
    fig.savefig("figures/kozai_quadrupole.pdf", bbox_inches="tight", dpi=300)


if __name__ == "__main__":
    main()
