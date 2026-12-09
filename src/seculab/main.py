import numpy as np

import seculab.constants as c
from seculab.bodies import Orbit, System

import matplotlib.pyplot as plt
import scienceplots

plt.style.use(["science", "grid"])

"""
IMPLEMENTATION PLAN:
- [ ] Simplest version of the problem: quadrupole, test particle Kozai-Lidov
"""

if __name__ == "__main__":
    # HD 80606: star + planet (inner), orbited by a stellar companion (outer)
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
    j, e = y[:3], y[3:]
    ecc = np.linalg.norm(e, axis=0)

    # Mutual inclination, angle between inner j and outer orbit's normal
    n_hat = system[1].j / np.linalg.norm(system[1].j)
    inc = np.degrees(np.arccos((n_hat @ j) / np.linalg.norm(j, axis=0)))

    # Plotting
    fig, (ax_e, ax_i) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
    ax_e.plot(t_myr, ecc)
    ax_e.set_ylabel("$e$")
    ax_i.plot(t_myr, inc)
    ax_i.set_ylabel("$i$ [deg]")
    ax_i.set_xlabel("$t$ [Myr]")
    fig.tight_layout()
    fig.savefig("figures/kozai_quadrupole.png", dpi=300)
    plt.show()
