"""
Script to plot PM simulation results versus LPT results.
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
import fastpt
import h5py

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

    snakemake = snakemake_interactive("pm_simulation_vs_lpt", workdir="../")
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
# Load simulation projections
pm_data = np.load(snakemake.input.pm)
za_data = np.load(snakemake.input.za)
lpt_data = np.load(snakemake.input.lpt)

# Load power spectra
pm_ps = np.load(snakemake.input.pm_ps)
za_ps = np.load(snakemake.input.za_ps)
lpt_ps = np.load(snakemake.input.lpt_ps)

# %%
# Get cosmological parameters for Flamingo
Omega_m, Omega_b, h, sigma_8, n_s, w = utils.get_cosmo_parameters(config, entry="flamingo_cosmo")

logging.info(
    f"Using cosmological parameters for Flamingo: "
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
# Load the power spectrum data
logging.info(
    "Columns in Flamingo power spectrum data: "
)
logging.info(
"k[h/Mpc],z=0.00,z=0.25,z=0.50,z=1.00,z=2.00"
)
path_flamingo = snakemake.input.flamingo
with h5py.File(path_flamingo, "r") as f:
    k_sim = f['z=0.00']['k'][:]  # in h/Mpc
    P_k_sim = f['z=0.00']['P(k)'][:]  # z=0.00 in Mpc**3
    shot_noise = f['z=0.00'].attrs['Shot noise (Mpc**3)']

# %%
# Compute linear power specrum
k_fpt = np.logspace(-2, 2, 1000) # in 1/Mpc

fpt = fastpt.FASTPT(
    k_fpt, low_extrap=-3, high_extrap=3, n_pad=int(0.5*len(k_fpt))
)
handler = fastpt.FPTHandler(fpt)

z = 0.0
print(f"Computing theory at redshift {z}")

P = handler.generate_power_spectra(
    method='camb',
    omega_m=Omega_m,
    omega_b=Omega_b,
    h=h,
    As=A_s,
    z=z
)

# %%
# Plot the comparison between PM simulation and LPT results
fig, (ax0, ax1, ax2) = plt.subplots(1, 3)

ax0.imshow(
    pm_data,
    cmap='magma'
)

ax0.set_title("Particle-Mesh")
ax0.axis("off")

ax1.imshow(
    za_data,
    cmap='magma'
)
ax1.set_title("Zel'dovich Approximation")
ax1.axis("off")

ax2.imshow(
    lpt_data,
    cmap='magma'
)
ax2.set_title("2LPT")
ax2.axis("off")

plt.savefig(snakemake.output.sim, bbox_inches='tight')
if ipython is not None:
    plt.show()
plt.close()

logging.info("Projection plots created")

# %%
# Plot power spectra comparison
fig, ax = plt.subplots()

k_vals = pm_ps[0]
pm_power = pm_ps[1]
za_power = za_ps[1]
lpt_power = lpt_ps[1]

ax.loglog(
    k_fpt,
    P,
    label='Linear Theory',
    color='k',
    ls='--'
)

ax.loglog(
    k_vals,
    pm_power,
    label="Particle-Mesh",
    color='C0'
)

ax.loglog(
    k_vals,
    za_power,
    label="Zel'dovich Approximation",
    color='C1'
)

ax.loglog(
    k_vals,
    lpt_power,
    label="2LPT",
    color='C2'
)

ax.scatter(
    k_sim / h, P_k_sim * h**3,
    label="Flamingo $z=0$",
    color="black",
    s=2
)

ax.set_xlim(8e-2, 3)
ax.set_ylim(5e-2, 1e4)
ax.set_xlabel(r"$k$ [$h\,\mathrm{Mpc}^{-1}$]")
ax.set_ylabel(r"$P(k)$ [$(\mathrm{Mpc}/h)^3$]")

ax.legend()

plt.savefig(snakemake.output.ps, bbox_inches='tight')
if ipython is not None:
    plt.show()
plt.close()
# %%
