"""
Plot non-linear power spectrum with different methods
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
from matplotlib.gridspec import GridSpec
import camb
import baccoemu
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

    snakemake = snakemake_interactive("non_linear_power_spectrum", workdir="../")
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
    f"Using cosmological parametters for Flamingo simulation: "
    f"Omega_m={Omega_m}, Omega_b={Omega_b}, h={h}, "
    f"sigma_8={sigma_8}, n_s={n_s}, w={w}"
)

# Get As using the rescaling
A_s = utils.sigma8_to_As(
    sigma_8,
    n_s,
    Omega_m,
    Omega_b,
    h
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

path_flamingo = snakemake.input.flamingo

with h5py.File(path_flamingo, "r") as f:
    k_sim = f["z=0.00"]['k'][:]
    Pk_dmo_z0 = f["z=0.00"]['P(k)'][:]


# %%
# Compute the linear power-spectrum with CAMB
pars = camb.CAMBparams()
pars.set_cosmology(
    H0=h * 100,
    ombh2=Omega_b * h**2,
    omch2=(Omega_m - Omega_b) * h**2,
)
pars.InitPower.set_params(As=A_s, ns=n_s)
pars.set_matter_power(redshifts=[0.0], kmax=100.0)

results = camb.get_results(pars)
kh, z, pk_linear = results.get_matter_power_spectrum(
    minkh=1e-4,
    maxkh=100.0,
    npoints=200
)

pars.NonLinear = camb.model.NonLinear_both
results.calc_power_spectra(pars)
kh, z, pk_non_linear = results.get_matter_power_spectrum(
    minkh=1e-4,
    maxkh=100.0,
    npoints=200
)

# Get the nonlinear part with Takahashi et al. 2012
pars.NonLinearModel.set_params(halofit_version='takahashi')
results.calc_power_spectra(pars)
kh, z, pk_non_linear_takahashi = results.get_matter_power_spectrum(
    minkh=1e-4,
    maxkh=100.0,
    npoints=200 
)

# Get the nonlinear power spectrum form BaccoEmu
emulator = baccoemu.Matter_powerspectrum()
k_bacco = kh[kh < 4.9]
k_bacco, pk_bacco = emulator.get_nonlinear_pk(
    k=k_bacco,
    cold=False,
    omega_cold=Omega_m - Omega_b,
    sigma8_cold=sigma_8,
    omega_baryon=Omega_b,
    ns=n_s,
    hubble=h,
    neutrino_mass=0.06,
    w0=-1.0,
    wa=0.0,
    k_lin = kh,
    pk_lin = pk_linear[0, :],
    expfactor=1.0
)

del emulator

# %%
output_file = snakemake.output[0]
fig = plt.figure()

gs = GridSpec(2, 1, height_ratios=[3, 1], hspace=0.0)

ax0 = fig.add_subplot(gs[0])
ax1 = fig.add_subplot(gs[1], sharex=ax0)

ax0.plot(k_sim / h, Pk_dmo_z0 * h**3, label="Flamingo DMO")

ax0.plot(kh, pk_linear[0, :], label=r"\texttt{CAMB} linear")
ax0.plot(kh, pk_non_linear[0, :], label=r"\texttt{CAMB HMCode2020}")
ax0.plot(kh, pk_non_linear_takahashi[0, :], label=r"\texttt{CAMB HaloFit} (Takahashi)")
ax0.plot(k_bacco, pk_bacco, label=r"\texttt{Bacco} emulator")

ax0.set_xscale('log')
ax0.set_yscale('log')
ax0.tick_params(axis='y', which='minor', length=4, width=0.8)
ax0.set_xlim(k_sim.min(), 100)
ax0.set_ylabel(r"$P(k)$ [$(\mathrm{Mpc}/h)^3$]")
ax0.get_xaxis().set_visible(False)

# Plot the ratio w.r.t. Flamingo DMO
interp_Pk_flamingo = np.interp(kh, k_sim / h, Pk_dmo_z0 * h**3)
ratio_linear = pk_linear[0, :] / interp_Pk_flamingo
ratio_non_linear = pk_non_linear[0, :] / interp_Pk_flamingo
ratio_non_linear_takahashi = pk_non_linear_takahashi[0, :] / interp_Pk_flamingo
ratio_bacco = pk_bacco / np.interp(k_bacco, k_sim / h, Pk_dmo_z0 * h**3)

ax1.plot(kh, ratio_linear - 1, 'C1')
ax1.plot(kh, ratio_non_linear - 1, 'C2')
ax1.plot(kh, ratio_non_linear_takahashi - 1, 'C3')
ax1.plot(k_bacco, ratio_bacco - 1, 'C4')

ax1.axhline(0.0, color='k', ls='--', lw=1)
ax1.axhspan(-0.02, 0.02, color='gray', alpha=0.5, label=r"$\pm 2\%$")
ax1.axhspan(-0.05, 0.05, color='gray', alpha=0.3, label=r"$\pm 5\%$")

ax1.set_xscale('log')
ax1.set_ylim(-0.1, 0.1)
ax1.set_xlabel(r"$k$ [$h\,\mathrm{Mpc}^{-1}$]")
ax1.set_ylabel(r"$\Delta P(k)$")
ax1.minorticks_on()

handles, labels = ax0.get_legend_handles_labels()
fig.legend(
    handles,
    labels,
    loc='upper center',
    bbox_to_anchor=(0.55, 0.03),
    frameon=False,
    ncol=2
)

handles, labels = ax1.get_legend_handles_labels()
ax0.legend(
    handles,
    labels,
    loc='lower left',
    fontsize=10
)

plt.savefig(output_file, dpi=300, bbox_inches='tight')
if ipython is not None:
    plt.show()
plt.close()
# %%
