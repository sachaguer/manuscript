"""
Plots the scaling relation of different densities in the Universe with the scale factor to illustrate Section 1.3.2.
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

# Import CLASS for the computations
from classy import Class

# Import utils toolbox
import utils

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

    snakemake = snakemake_interactive("rho_scaling_with_a", workdir="../")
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
# Create the Class object using LCDM
LCDM = Class()

# Default parameters
Omega_m, Omega_b, h, sigma_8, n_s, w = utils.get_cosmo_parameters(config)

# Update parameters in the Class object
LCDM.set({
    'Omega_cdm': Omega_m - Omega_b,
    'Omega_b': Omega_b,
    'h': h,
    'sigma8': sigma_8,
    'n_s': n_s,
    'w0_fld': w,
    'wa_fld': 0.0,
    'Omega_Lambda': 0.0,
})

# %%
# Compute the background
baLCDM = LCDM.get_background()
logging.info(baLCDM)

# %%
# Fetch quantities
z = baLCDM['z']
a = 1. / (1. + z)

rho_g = baLCDM['(.)rho_g']  # Photons
rho_ur = baLCDM['(.)rho_ur']  # massless neutrinos
rho_cdm = baLCDM['(.)rho_cdm']  # Cold dark matter
rho_b = baLCDM['(.)rho_b']  # Baryons
rho_lambda = baLCDM['(.)rho_fld']  # Cosmological constant / Dark energy
rho_m = rho_cdm + rho_b  # Total matter density
rho_r = rho_g + rho_ur  # Total radiation density

derived_params = LCDM.get_current_derived_parameters(
    ['z_rec', 'z_eq', 'age']
)
z_rec = derived_params['z_rec']
z_eq = derived_params['z_eq']
age = derived_params['age']

# %%
# Compute unit conversion from CLASS Mpc-2 to solar mass / Mpc^3

G = 4.30091e-9  # Mpc * (km/s)^2 / Msun
c = 299792.458  # km/s

conversion_factor = 3 * c**2 / (8 * np.pi * G)  # Msun / Mpc^3

# Apply the conversion factor
rho_r *= conversion_factor
rho_m *= conversion_factor
rho_lambda *= conversion_factor

# %%
# Plot the scaling relations
output_fig = snakemake.output[0]
fig, ax = plt.subplots()

# Plot the densities
ax.plot(a, rho_r, label=r"$\rho_{r} \propto a^{-4}$")
ax.plot(a, rho_m, label=r"$\rho_{m} \propto a^{-3}$")
ax.plot(a, rho_lambda, label=r"$\rho_{\rm DE} \propto a^{0}$")

# Add vertical lines for recombination and matter-radiation equality
ax.axvline(1.0 / (1.0 + z_eq), color='gray', linestyle='--')
ax.text(
    1.0 / (1.0 + z_eq) * 0.68, 1e16, "Matter-Radiation Equality",
    rotation=90, va='center', ha='left', color='black', fontsize=12
)
ax.axvline(1.0 / (1.0 + z_rec), color='gray', linestyle=':')
ax.text(
    1.0 / (1.0 + z_rec) * 0.70, 2e15, "Recombination (CMB)",
    rotation=90, va='center', ha='left', color='black', fontsize=12
)

ax.axvspan(
    1/(1 + 2.0), 1,
    color='gray', alpha=0.2,
    label="Probed by LSS observations"
)

ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlim(1e-5, 1)
ax.set_ylim(1e10, 1e27)
ax.set_xlabel("Scale factor $a$")
ax.set_ylabel(r"Density $\rho$ [M$_\odot$ Mpc$^{-3}$]")

# Add secondary x-axis in redshift (z = 1/a - 1) on the top
secax = ax.secondary_xaxis(
    'top',
    functions=(lambda a: 1.0 / a - 1.0, lambda z_val: 1.0 / (z_val + 1.0))
)

ax.text(
    0.6, 1.08, "Redshift $z$",
    transform=ax.transAxes,
    ha='center',
    va='bottom'
)
# Existing ticks
z_ticks = [1e5, 1e4, 1e2, 10, 1, 0]

# Add recombination and equality
z_ticks += [z_rec, z_eq]

secax.set_ticks(z_ticks)

secax.set_xticklabels([
    r"$10^5$",
    r"$10^4$",
    r"$10^2$",
    r"$10$",
    r"$1$",
    r"$0$",
    "",
    "",
])

# Manually add rotated labels for eq & rec
for z_val, label in [
    (z_eq, rf"$z_{{\rm eq}}={z_eq:.0f}$"),
    (z_rec, rf"$z_{{\rm rec}}={z_rec:.0f}$"),
]:
    ax.text(
        z_val, 1.02, label,
        transform=secax.get_xaxis_transform(),
        rotation=30,
        ha='center',
        va='bottom',
        fontsize=10
    )

ax.legend()

# Add the age of the Universe today
ax.text(
    0.02, 1e20, f"Age of Universe: {age:.2f} Gyr",
    va="center", ha="center"
)

plt.savefig(output_fig)
if ipython is not None:
    plt.show()
plt.close(fig)

# %%
logging.info("Plot generation completed")