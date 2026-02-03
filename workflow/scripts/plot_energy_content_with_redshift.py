"""
Plots the evolution of the energy content of the Universe with time.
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

    snakemake = snakemake_interactive("energy_content_with_redshift", workdir="../")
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
        logging.StreamHandler(sys.stdout),
    ],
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
a = 1 / (1+z)

Omega_m_w_redshift = baLCDM['Omega_m(z)']
Omega_r_w_redshift = baLCDM['Omega_r(z)']
rho_fld = baLCDM['(.)rho_fld']  # Dark energy
rho_crit = baLCDM['(.)rho_crit']  # Critical density
Omegafld_w_redshift = rho_fld / rho_crit

derived_params = LCDM.get_current_derived_parameters(
    ['z_rec', 'z_eq']
)
z_rec = derived_params['z_rec']
z_eq = derived_params['z_eq']


# %%
output_fig = snakemake.output[0]
fig, ax = plt.subplots(constrained_layout=True)

# Plot the densities
ax.plot(a, Omega_m_w_redshift, label=r'Matter $\Omega_m(z)$')
ax.plot(a, Omega_r_w_redshift, label=r'Radiation $\Omega_r(z)$')
ax.plot(a, Omegafld_w_redshift, label=r'Dark Energy $\Omega_{\rm DE}(z)$')

# Add vertical lines for recombination and matter-radiation equality
ax.axvline(1.0 / (1.0 + z_eq), color='gray', linestyle='--')
ax.axvline(1.0 / (1.0 + z_rec), color='gray', linestyle=':')



ax.set_xscale('log')
ax.set_xlabel(r'Scale factor $a$')
ax.set_ylabel(r'Energy content fraction $\Omega_i(z)$')

plt.xlim(1e-5, 1.0)

secax = ax.secondary_xaxis('top', functions=(
    lambda a: 1.0 / a - 1.0,
    lambda z: 1.0 / (1.0 + z)
))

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
        fontsize=9
    )

ax.axvspan(
    1/(1 + 2.0), 1,
    color='gray', alpha=0.2,
    label="Probed by LSS observations"
)

# Add ticks on each side and direct inside
ax.yaxis.minorticks_on()
ax.tick_params(
    axis='y',
    direction='in',
    right=True,
    which='both'
)

ax.tick_params(
    axis='x',
    direction='in',
    which='both'
)

secax.tick_params(
    axis='x',
    direction='in',
    which='both'
)

# Plot legend
handles, labels = ax.get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.55, 0.03),
    frameon=False,
    ncol=2
)

plt.savefig(output_fig, bbox_inches='tight')
if ipython is not None:
    plt.show()
plt.close()

# %%
# Log out
logging.info("Finished successfully")
# %%
