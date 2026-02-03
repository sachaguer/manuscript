"""
Plot hydro DMO ratio for Flamingo simulations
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
import h5py
import baccoemu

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

    snakemake = snakemake_interactive("hydro_dmo_ratio_flamingo", workdir="../")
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
Omega_m, Omega_b, h, sigma_8, n_s, w = utils.get_cosmo_parameters(
    config, entry="flamingo_cosmo"
)

logging.info(
    f"Using cosmological parameters for Flamingo simulation: "
    f"Omega_m={Omega_m}, Omega_b={Omega_b}, h={h}, "
    f"sigma_8={sigma_8}, n_s={n_s}, w={w}"
)

# Get As using the rescaling
A_s = utils.sigma8_to_As(
    sigma_8,
    n_s,
    Omega_m,
    Omega_b,
    h,
)[0]
logging.info(f"Computed A_s from sigma_8: {A_s}")

# %%
# Load Flamingo power spectrum data
logging.info(
    "Columns in Flamingo power spectrum data: "
)
logging.info(
"k[h/Mpc],z=0.00,z=0.25,z=0.50,z=1.00,z=2.00"
)

path_flamingo_hydro = snakemake.input.flamingo_hydro
path_flamingo_dmo = snakemake.input.flamingo_dmo

with h5py.File(path_flamingo_hydro, "r") as f_hydro, h5py.File(path_flamingo_dmo, "r") as f_dmo:
    k_sim = f_hydro['z=0.00']['k'][:]  # in h/Mpc

    P_hydro_z0 = f_hydro['z=0.00']['P(k)'][:]
    P_dmo_z0 = f_dmo['z=0.00']['P(k)'][:]

    ratio_z0 = P_hydro_z0 / P_dmo_z0

# %%
# Compute the boost factor with Bacco emu
params = {
    'omega_cold'    :  Omega_m - Omega_b,
    'sigma8_cold'   :  sigma_8,
    'omega_baryon'  :  Omega_b,
    'ns'            :  n_s,
    'hubble'        :  h,
    'neutrino_mass' :  0.06,
    'w0'            : -1.0,
    'wa'            :  0.0,
    'expfactor'     :  1,

    'M_c'           :  13.2,
    'eta'           : -0.5,
    'beta'          : -0.22,
    'M1_z0_cen'     : 10.5,
    'theta_out'     : 0.25,
    'theta_inn'     : -0.86,
    'M_inn'         : 13.4
}

emulator = baccoemu.Matter_powerspectrum()
k = np.logspace(-2, np.log10(emulator.emulator['nonlinear']['k'].max()), num=100)
k, S = emulator.get_baryonic_boost(k=k, **params)

params = {
    'omega_cold'    :  Omega_m - Omega_b,
    'sigma8_cold'   :  sigma_8,
    'omega_baryon'  :  Omega_b,
    'ns'            :  n_s,
    'hubble'        :  h,
    'neutrino_mass' :  0.06,
    'w0'            : -1.0,
    'wa'            :  0.0,
    'expfactor'     :  1,
    'eta'           : -0.5,
    'beta'          : -0.22,
    'M1_z0_cen'     : 10.5,
    'theta_out'     : 0.25,
    'theta_inn'     : -0.86,
    'M_inn'         : 13.4
}
S_samples = []
M_c_list = [13.0, 13.2, 13.5, 13.8, 14.0, 14.3]

for M_c in M_c_list:
    params['M_c'] = M_c
    k, S_sample = emulator.get_baryonic_boost(k=k, **params)
    S_samples.append(S_sample)

# %%
output_path = snakemake.output[0]
fig, ax = plt.subplots(1, 1)

ax.plot(k_sim / h, ratio_z0, color='C3', label="Flamingo")
ax.plot(k, S, color='C0', label="Baccoemu")

for i, M_c in enumerate(M_c_list):
    if i == len(M_c_list) - 1:
        ax.plot(k, S_samples[i], color='C0', ls='--', label=r"$\log(M_c) \in [13.0, 14.3]$", alpha=0.5)
    else:
        ax.plot(k, S_samples[i], color='C0', ls='--', alpha=0.5)

ax.axhline(1.0, color='k', ls='--', lw=1)
ax.axhspan(0.99, 1.01, color='gray', alpha=0.5)
ax.axhspan(0.95, 1.05, color='gray', alpha=0.3)

ax.set_xscale('log')
ax.set_xlim(k_sim.min(), 100)
ax.set_ylim(0.75, 1.08)
ax.set_xlabel(r'$k$ [h/Mpc]')
ax.set_ylabel(r'$P_{\rm hydro}(k)/P_{\rm DMO}(k)$')

ax.legend(frameon=False)

plt.savefig(output_path, dpi=300, bbox_inches='tight')
if ipython is not None:
    plt.show()
plt.close()
# %%
