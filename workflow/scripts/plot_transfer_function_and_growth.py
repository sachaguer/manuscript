"""
Plot a figure showing the transfer function and the growth factor
"""
# %%
# if interactive
import os
import sys
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Your Import here
import camb
from camb import model, initialpower

# Import utils toolbox
import utils

# %%
try:
    from IPython import get_ipython
    ipython = get_ipython()
except Exception:
    ipython = None

# enable autoreload for interactive session
if ipython is not None:
    ipython.run_line_magic("load_ext", "autoreload")
    ipython.run_line_magic("autoreload", "2")
else:
    # Force unbuffered stdout and stderr
    sys.stdout = os.fdopen(sys.stdout.fileno(), "w", buffering=1)
    sys.stderr = os.fdopen(sys.stderr.fileno(), "w", buffering=1)

if ipython is not None:
    ipython.run_line_magic("matplotlib", "inline")
    os.chdir(
        os.path.abspath("./")
    )

    from snakemake_helpers import snakemake_interactive

    snakemake = snakemake_interactive("transfer_function_and_growth", workdir="../")
else:
    from snakemake.script import snakemake

params = snakemake.params
config = snakemake.config

computing_center = config.get("computing_center", None)
if computing_center == 'candide':
    print("Running on Candide")
    # Trick to plot with TeX
    os.environ["LD_LIBRARY_PATH"] = ""
    os.environ["CONDA_PREFIX"] = "/home/guerrini/.conda/envs/phd_manuscript"

# Load matplotlib plot style
plt.style.use(config["plot_style"])

# Load seaborn color palette
sns.set_palette(config["sns_color_palette"])

# Ensure log directory exists
logfile = snakemake.log[0]
Path(logfile).parent.mkdir(parents=True, exist_ok=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(logfile),
        logging.StreamHandler(sys.stdout)
    ]
)

logging.info("Starting plot generation")
logging.info(f"Output file: {snakemake.output[0]}")

# %%
# Create the CAMB object
pars = camb.CAMBparams()

# Extract the cosmological parameters from the config file
Omega_m, Omega_b, h, sigma_8, n_s, w = utils.get_cosmo_parameters(config)

# Update parameters in the Class object
pars.set_cosmology(
    H0=h*100,
    ombh2=Omega_b*h**2,
    omch2=(Omega_m - Omega_b)*h**2
)

As = utils.sigma8_to_As(sigma_8, n_s, Omega_m, Omega_b, h)

pars.InitPower.set_params(
    As=As,
    ns=n_s
)

# Required for transfer function and growth factor
pars.set_matter_power(
    redshifts=[0.0, 0.5, 0.8, 1.2, 1.5],
    kmax=10.0
)

pars.NonLinear = model.NonLinear_none

# %%
# Get results
results = camb.get_results(pars)

# Get matter power spectra
kh, z, pk = results.get_matter_power_spectrum(minkh=1e-4, maxkh=10.0, npoints=200)

# %%
output_fig = snakemake.output[0]
fig, ax = plt.subplots()

for i, redshift in enumerate(z):
    ax.loglog(
        kh,
        pk[i],
        label=f"z={redshift:.1f}"
    )

idx = 0
ax.plot(
    [kh[0], kh[100]],
    [pk[idx][0], kh[100]**n_s * pk[idx][0] / kh[0]**n_s],
    c='k',
    ls='--',
    label=r"$P(k) \propto k^{n_s}$"
)

ax.set_xlabel(r"$k$ [$h\,\mathrm{Mpc}^{-1}$]")
ax.set_ylabel(r"$P(k)$ [$(\mathrm{Mpc}/h)^3$]")

ax.legend()

plt.savefig(output_fig, bbox_inches='tight')
if ipython is not None:
    plt.show()
plt.close()

logging.info("Plot saved successfully")

# %%
