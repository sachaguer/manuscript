"""
Plot power spectrum using Eulerian perturbation theory and compare with Horizon power specturm data.
"""
# %%
# if interactive
import os
import sys
import logging
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import seaborn as sns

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

    snakemake = snakemake_interactive("power_spectrum_eulerian_pt", workdir="../")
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
# Get the simulation used
simulation = snakemake.params.get("simulation", "Horizon")
print(f"Using simulation: {simulation}")
assert simulation in ["Horizon", "Flamingo"], "Simulation must be either 'Horizon' or 'Flamingo'"

# Get cosmological parameters for Flamingo
cosmo_params_entry = "horizon_cosmo" if simulation=="Horizon" else "flamingo_cosmo"
Omega_m, Omega_b, h, sigma_8, n_s, w = utils.get_cosmo_parameters(config, entry=cosmo_params_entry)

logging.info(
    f"Using cosmological parameters for {simulation}: "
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
if simulation == "Flamingo":
    # Load Flamingo power spectrum data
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
else:
    #Load Horizon power spectrum data
    logging.info(
        "Columns in Horizon power spectrum data: "
    )
    logging.info(
        "k[h/Mpc],z=1.7750e-02,z=2.2876e-01,z=5.1889e-01,z=1.0268e+00,z=1.9655e+00,z=3.0006e+00,z=3.3339e+00,z=3.7369e+00,z=4.2438e+00,z=4.9261e+00"
    )
    path_horizon = snakemake.input.horizon
    output = np.loadtxt(path_horizon).T

    k_sim = output[0] # in h/Mpc
    P_k_sim = output[1] # dimensionless

# %%
# Compute linear power spectrum using FastPT
k_fpt = np.logspace(-2, 2, 1000) # in 1/Mpc

fpt = fastpt.FASTPT(
    k_fpt, low_extrap=-3, high_extrap=3, n_pad=int(0.5*len(k_fpt))
)
handler = fastpt.FPTHandler(fpt)

z = 0.0 if simulation=='Flamingo' else 0.017750
print(f"Computing theory at redshift {z}")

P = handler.generate_power_spectra(
    method='camb',
    omega_m=Omega_m,
    omega_b=Omega_b,
    h=h,
    As=A_s,
    z=z
)

# Calculate an individual term using the handler
P_1loop = handler.get("P_1loop", P=P)

# %%
# Plot script for the Flamingo simulations
if simulation == "Flamingo":
    fig, ax0 = plt.subplots(1, 1)

    ax0.plot(
        k_fpt,
        P,
        label="Linear PT"
    )

    ax0.plot(
        k_fpt,
        P_1loop,
        label="1-loop PT"
    )

    ax0.plot(
        k_fpt,
        P + P_1loop,
        label="Linear + 1-loop PT"
    )

    ax0.scatter(
        k_sim / h, P_k_sim * h**3,
        label="Flamingo $z=0$",
        color="black",
        s=2
    )

    ax0.set_xscale('log')
    ax0.set_yscale('log')
    ax0.set_xlim(1e-2, 100)
    ax0.set_xlabel(r"$k$ [$h\,\mathrm{Mpc}^{-1}$]")
    ax0.set_ylabel(r"$P(k)$ [$(\mathrm{Mpc} / h)^{3}$]")

    ax0.legend(loc='upper right', fontsize=11)

    # inset axes
    x1, x2, y1, y2 = 1e-2, 3e-1, 1e3, 3e4
    axins = ax0.inset_axes(
        [0.08, 0.1, 0.47, 0.47],
        xlim=(x1, x2), ylim=(y1, y2), xticklabels=[], yticklabels=[]
    )

    ax0.indicate_inset_zoom(axins, edgecolor="black")

    axins.scatter(
        k_sim / h, P_k_sim * h**3,
        color='black',
        s=2
    )

    axins.plot(
        k_fpt,
        P
    )

    axins.plot(
        k_fpt,
        P + P_1loop,
        color="C2"
    )

    axins.set_xscale('log')
    axins.set_yscale('log')

    if ipython is not None:
        plt.show()
    plt.savefig(snakemake.output[0])
    plt.close()

# %%
# Plotting script for Horizon
if simulation=="Horizon":
    fig, ax0 = plt.subplots(1, 1)

    ax0.plot(
        k_fpt,
        P,
        label="Linear PT"
    )

    ax0.plot(
        k_fpt,
        P_1loop,
        label="1-loop PT"
    )

    ax0.plot(
        k_fpt,
        P + P_1loop,
        label="Linear + 1-loop PT"
    )

    ax0.scatter(
        k_sim , P_k_sim * (2 * np.pi**2)/k_sim**3,
        label="Horizon $z=0.017$",
        color="black",
        s=2
    )

    ax0.set_xscale('log')
    ax0.set_yscale('log')
    ax0.set_xlim(1e-2, 100)
    ax0.set_xlabel(r"$k$ [$h\,\mathrm{Mpc}^{-1}$]")
    ax0.set_ylabel(r"$P(k)$ [$(\mathrm{Mpc} / h)^{3}$]")

    ax0.legend()

    if ipython is not None:
        plt.show()
    plt.savefig(snakemake.output[0])
    plt.close()


# %%
