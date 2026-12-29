# SecuLab - Solves secular equations of motion with various additional effects

Based on SecuLab - [eugeneg88/SecuLab](https://github.com/eugeneg88/SecuLab)

Welcome to SecuLab!

SecuLab is a Python package for the integration of the secular equations of motion of three-body hierarchical systems.
Written by Alec Stanley and based on Evgeni Grishin's original code for studying various dynamical configurations focusing on hierarchical triples.

## Secular Equations

* **Secular evolution to octupole order**

* **Single-averaging corrections**
Based on [Luo et al. (2016)](https://ui.adsabs.harvard.edu/abs/2016MNRAS.458.3060L) and [Grishin et al. (2018)](https://ui.adsabs.harvard.edu/abs/2018MNRAS.481.4907G).

* **Back-reaction on the outer orbit**


## Additional Forces

* **Conservative short-range forces**
(GR, tides), based on [Liu et al. (2015)](https://ui.adsabs.harvard.edu/abs/2015MNRAS.447..747L).

* **Tidal friction**
Equilibrium tides from [Hut (1981)](https://ui.adsabs.harvard.edu/abs/1981A%26A....99..126H) (see [Fabrycky and Tremaine (2007)](https://ui.adsabs.harvard.edu/abs/2007ApJ...669.1298F) for more modern equations).

## Clone / Download

You need to have [git](https://git-scm.com/) installed. Clone the repository using this command, which will create a folder of SecuLab:

```bash
git clone https://github.com/alecstanley-git/SecuLab.git
```

[`uv sync`](https://docs.astral.sh/uv/) installs all the required Python dependencies. Run it inside the folder. Refer to [`pyproject.toml`](pyproject.toml) for a list of dependencies if you choose not to use `uv`.

The code requires a LaTeX installation for the plot style. Without this, change the style in [`main.py`](src/seculab/main.py) to `["science", "no-latex", "grid"]`.

The latest copy of Evgeni's original code has been preserved in [`src/evgeni`](src/evgeni). My code is in [`src/seculab`](src/seculab).

## Usage

To run the code, simply use:

```bash
uv run main
```

This will run the [main script](src/seculab/main.py) as written and will save the figures to the [`figures`](figures) directory. The main script contains all the options required to configure the system, including switching on and off any physical effects and tweaking the orbit parameters.

The code also comes with a [profiler script](src/seculab/profile.py) which calls [`pyinstrument`](https://pyinstrument.readthedocs.io/). This takes much longer than a normal run since it disables [`numba`](https://numba.pydata.org/) so you can see where the most expensive functions are. It is not as straightforward to profile the code with the compiled functions from `numba`. The script will open the report in a browser window.

```bash
uv run prof
```

## Tests

The tests check the equations and the integrator against published results. They were written with the help of AI. Run them from the project folder, using [uv](https://docs.astral.sh/uv/):

```bash
uv run pytest
```

The full suite takes a few seconds. To run only some of the tests, pick a file or a keyword:

```bash
uv run pytest tests/test_bodies.py
uv run pytest -k octupole
```

[`tests/test_bodies.py`](tests/test_bodies.py) covers the setup of a system: converting orbital elements to vectors and back, input validation, timescales, and the strength of each extra force. [`tests/test_secular.py`](tests/test_secular.py) covers the equations of motion and full integrations:

| Physics | Checked against |
|---|---|
| Quadrupole | Conserved quantities, and the analytic maximum eccentricity and critical inclination |
| Octupole | Conserved quantities, and orbit flips |
| Back-reaction on the outer orbit | Conservation of total angular momentum and energy, and Evgeni's code |
| Short-range forces | [Liu et al. (2015)](https://ui.adsabs.harvard.edu/abs/2015MNRAS.447..747L), the perihelion precession of Mercury, and Evgeni's code |
| Single averaging | An integration that follows the outer body around its orbit, as in [Luo et al. (2016)](https://ui.adsabs.harvard.edu/abs/2016MNRAS.458.3060L) |
| Tidal dissipation | The rates of [Hut (1981)](https://ui.adsabs.harvard.edu/abs/1981A%26A....99..126H) and [Fabrycky and Tremaine (2007)](https://ui.adsabs.harvard.edu/abs/2007ApJ...669.1298F), and circularisation at constant angular momentum |

The comparisons with Evgeni's code skip the few terms where the two are known to differ. The comments in the tests explain each one.

## License

My code is released under the [MIT License](LICENSE). This does not cover Evgeni's original code in [`src/evgeni`](src/evgeni), which remains the property of its author.
