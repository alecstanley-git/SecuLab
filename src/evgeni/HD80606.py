import evgeni.seculab_main as sl
import numpy as np
import matplotlib.pyplot as plt
import matplotlib


# %%
def get_rnot(smas, masses):
    tot_mass = masses[0] + masses[1] + masses[2]
    out_mass = masses[2]
    in_mass = masses[0] + masses[1]
    pin = 2 * np.pi * (smas[0] ** 3 / sl.G / in_mass) ** 0.5
    pout = 2 * np.pi * (smas[1] ** 3 / sl.G / tot_mass) ** 0.5
    t_sec_in = (tot_mass / out_mass * pout**2 / pin) / 2.0 / np.pi
    t_gt = 3 / (8.0 * np.pi * sl.G * sl.rho_0) * (sl.G * tot_mass / smas[1] ** 3) ** 0.5
    myr = 1e6 * sl.sec_in_yr
    return t_sec_in / myr, t_gt / myr, t_sec_in / t_gt


" logical flags, defaults "

sl.octupole_flag = True  # Octupole evolution
sl.backreaction_flag = True  # Full (not test particle) limit
sl.galactic_tide_flag = False  # Galactic tides from Heisler and tremaine (1986)
sl.quad_flag = False  # quadruple 3+1 systems, not yet tested!
sl.conservative_extra_forces_flag = (
    True  # GR, tifal and rotational bulges and extra precession
)
sl.GW_flag = False  # gravitational wave dissipation
sl.single_averaging_flag = True  # effective single averaging corrections
sl.diss_tides_flag = True  # dissipative tides
sl.stopping_user_defined_flag = True
sl.a_stop = 0.05 * sl.au  # cm
sl.peri_stop = sl.au * 0.01  # cm
sl.f_dyn = 0.0
sl.dynamical_variables_flag = False
sl.bh_flag = False  # is the first one a bh?

"e, inc, omega, nodes"
bin_A_vec = sl.init_binary(0.1, 85.6 * np.pi / 180.0, 0 * np.pi / 180.0, 0 * np.pi)
bin_B_vec = sl.init_binary(0.5, 0 * np.pi / 180, 0, 0 * np.pi)
# %%
# if len(eccA)>100:
#   bin_A_vec = sl.init_binary(eccA[-1], incA[-1], omegaA[-1]*np.pi/180., nodesA[-1]*np.pi)
#  bin_B_vec = sl.init_binary(eccB[-1], incB[-1], omegaB[-1], nodesB[-1]*np.pi)
masses = [1.1 * sl.msun, 7.8 / 1047 * sl.msun, 1.1 * sl.msun, 1e-10 * sl.msun]
smas = [5 * sl.au, 1000 * sl.au, 1e10 * sl.au]
rs = [1e0 * sl.rsun, 1e0 * sl.rjup]
ks = [0.028, 0.51]

# visc_ts2 = [0.041*sl.sec_in_yr, 0.0026*sl.sec_in_yr]
### visc 0.03964092043787958, 0.00039237160813577506] - the WM from Q


def i_in(m1, m2, a1):
    return np.sqrt((sl.G * (m1 + m2)) / a1**3)


def get_t_visc(Q, i, k, R, m):
    t_visc = Q * i * (3 / 4) * (((1 + 2 * k) ** 2) / k) * (R**3 / (sl.G * m))
    return t_visc


i1 = i_in(masses[0], masses[1], smas[0])
Q = [1e6, 3e5]
visc_ts = [
    get_t_visc(Q[0], i1, ks[0], rs[0], masses[0]),
    get_t_visc(Q[1], i1, ks[1], rs[1], masses[1]),
]  # [t_visc1, t_visc2]
# visc_ts = [50*sl.sec_in_yr, 0.001*sl.sec_in_yr] ##- FT values

# %%
t_end_myr = 1000
import time

start_time = time.time()
sol, t = sl.run_sim(
    t_end_myr, bin_A_vec, bin_B_vec, masses, smas, rs, ks, visc_ts, 50000
)
print("--- %s seconds ---" % (time.time() - start_time))

(
    t_sim,
    eccA,
    incA,
    nodesA,
    omegaA,
    eccB,
    incB,
    nodesB,
    omegaB,
    incAB,
    smaA,
    smaB,
    pericenterA,
) = sl.get_element_solution(sol, t, smas, masses)
# %%
plt.rc("text", usetex=False)
plt.rc("font", family="serif")
# plt.figure(figsize=(8,10))
matplotlib.rcParams.update({"font.size": 16})
plt.subplots_adjust(left=0.16, right=0.96, top=0.93, bottom=0.1)

plt.subplot(221)
plt.plot(
    [x / sl.sec_in_yr / 1e9 for x in t_sim],
    np.degrees(incAB),
    "r",
    label=r"$f_{\rm dyn}=0.0$",
    alpha=0.7,
    linewidth=2,
)
plt.legend(fontsize=20, loc="best")
plt.ylabel(r"$i$ " "[deg]", fontsize=20)
# plt.xscale('log')

plt.subplot(222)
plt.plot(
    [x / sl.sec_in_yr / 1e9 for x in t_sim],
    eccA,
    "r",
    alpha=0.8,
    label=r"$e_1$",
    linewidth=2,
)
# plt.yscale('log')
plt.ylabel("e", fontsize=20)
# plt.xlim(0,13)
plt.legend(fontsize=20, loc="best")
# plt.xscale('log')
plt.ylabel("e", fontsize=20)

plt.subplot(223)

plt.plot(
    [x / sl.sec_in_yr / 1e9 for x in t_sim],
    [x / sl.au for x in smaA],
    "r",
    label=r"$a_1$",
    alpha=0.8,
    linewidth=2,
)  # plots a1
plt.plot(
    [x / sl.sec_in_yr / 1e9 for x in t_sim],
    [x / sl.au for x in pericenterA],
    "b",
    label=r"$q$",
    alpha=0.8,
    linewidth=2,
)  # plots pericenter
plt.xlabel(r"$t$" " [Gyr]", fontsize=20)
plt.yscale("log")
plt.ylabel(r"$a$ [au]", fontsize=20)
plt.legend(fontsize=18, loc="best")
# plt.xscale('log')

plt.subplot(224)

plt.plot(
    [x / sl.sec_in_yr / 1e9 for x in t_sim],
    [x / np.pi for x in omegaA],
    "r",
    label=r"$\omega_1$",
    alpha=0.8,
    linewidth=2,
)
plt.xlabel(r"$t$" " [Gyr]", fontsize=20)
plt.ylabel(r"$\omega/\pi$ [rad]", fontsize=20)  # plt.ylim(-np.pi,np.pi)
plt.legend(fontsize=18, loc="best")
plt.xlabel(r"$t$" " [Gyr]", fontsize=20)

