"""
Script to illustrate the impact of systematics on the cosmic shear power spectrum.
Author: Sacha Guerrini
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
import pyccl as ccl
from jax_cosmo.redshift import smail_nz
from sp_validation.rho_tau import SquareRootScale
from matplotlib import scale as mscale
from matplotlib.gridspec import GridSpec

mscale.register_scale(SquareRootScale)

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

    snakemake = snakemake_interactive("plot_c_ell_systematics", workdir="../")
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
# Load cosmological parameters
Omega_m, Omega_b, h, sigma_8, n_s, w = utils.get_cosmo_parameters(config)
Omega_c = Omega_m - Omega_b
mnu = snakemake.params.get("mnu", 0.06)
log_T_AGN_fid = snakemake.params.get("log_T_AGN_fid", 7.8)

# %%
# Get a Smail nz redshift distribution
nz = smail_nz(1., 2., 1.)

# %%
# Create a CCL cosmology object 
cosmo_fid = ccl.Cosmology(
    Omega_c=Omega_c,
    Omega_b=Omega_b,
    h=h,
    sigma8=sigma_8,
    n_s=n_s,
    m_nu=mnu,
    transfer_function="boltzmann_camb",
    matter_power_spectrum="camb",
    extra_parameters={
        "camb" : {
        "nonlinear": True,
        "halofit_version": "mead2020", # Baryonic feedback turned off
        "HMCode_logT_AGN": log_T_AGN_fid,
        "kmax": 20,
        "kmax_extrapolate": 500,
        }
    }
)

# %%
# Get redshifts
z = np.linspace(0, 4, 1024)
# Get the theory cell
lens = ccl.WeakLensingTracer(cosmo_fid, dndz=(z, nz(z)))
ell = np.arange(2,2049)
theory_cl_ccl = ccl.angular_cl(cosmo_fid, lens, lens, ell=ell)

# Get the cell modified by the m-bias and the c-bias
c = snakemake.params.get("c", 1e-4)
m_p = snakemake.params.get("m", 2e-2)
m_m = -m_p

theory_cl_m_bias_p = (1 + m_p)**2 * theory_cl_ccl
theory_cl_m_bias_m = (1 + m_m)**2 * theory_cl_ccl

# Estimate the spectra with intrinsic alignment
a_ia = snakemake.params.get("a_ia", 1.0)
lens_ia = ccl.WeakLensingTracer(cosmo_fid, dndz=(z, nz(z)), ia_bias=(z, a_ia*np.ones_like(z)))
theory_cl_ia = ccl.angular_cl(cosmo_fid, lens_ia, lens_ia, ell=ell)

# Estimate the spectra with baryonic feedback
cosmo_baryons = ccl.Cosmology(
    Omega_c=Omega_c,
    Omega_b=Omega_b,
    h=h,
    sigma8=sigma_8,
    n_s=n_s,
    m_nu=mnu,
    transfer_function="boltzmann_camb",
    matter_power_spectrum="camb",
    extra_parameters={
        "camb" : {
        "nonlinear": True,
        "halofit_version": "mead2020_feedback", # Baryonic feedback turned
        "HMCode_logT_AGN": log_T_AGN_fid,
        "kmax": 20,
        "kmax_extrapolate": 500,
        }
    }
)
lens_baryons = ccl.WeakLensingTracer(cosmo_baryons, dndz=(z, nz(z)))
theory_cl_baryons = ccl.angular_cl(cosmo_baryons, lens_baryons, lens_baryons, ell=ell)

# Compute a spectra with a lower sigma_8 by 2%
cosmo_sigma8_m2 = ccl.Cosmology(
    Omega_c=Omega_c,
    Omega_b=Omega_b,
    h=h,
    sigma8=sigma_8 * 0.98,
    n_s=n_s,
    m_nu=mnu,
    transfer_function="boltzmann_camb",
    matter_power_spectrum="camb",
    extra_parameters={
        "camb" : {
        "nonlinear": True,
        "halofit_version": "mead2020", # Baryonic feedback turned off
        "HMCode_logT_AGN": log_T_AGN_fid,
        "kmax": 20,
        "kmax_extrapolate": 500,
        }
    }
)
lens_sigma8_m2 = ccl.WeakLensingTracer(cosmo_sigma8_m2, dndz=(z, nz(z)))
theory_cl_sigma8_m2 = ccl.angular_cl(cosmo_sigma8_m2, lens_sigma8_m2, lens_sigma8_m2, ell=ell)

# %%
# Plot the figure (pyplot-style)
fig = plt.figure()

gs = GridSpec(2, 1, height_ratios=[3, 1], hspace=0.0)

ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1], sharex=ax1)

# Plot the fiducial curve
ax1.plot(
    ell,
    ell*theory_cl_ccl,
    label="Fiducial"
)

# Plot the systematics curves
ax1.plot(
    ell,
    ell*theory_cl_m_bias_p,
    label=fr"$m$-bias: +{m_p:.2g}"
)
ax1.plot(
    ell,
    ell*theory_cl_m_bias_m,
    label=fr"$m$-bias: {m_m:.2g}"
)
ax1.plot(
    ell,
    ell*theory_cl_ia,
    label=fr"$A_{{\rm IA}}$: {a_ia:.2g}"
)
ax1.plot(
    ell,
    ell*theory_cl_baryons,
    label=fr"Baryonic feedback: $\log T_{{\rm AGN}} = {log_T_AGN_fid:.1f}$",
    color='C6'
)
ax1.plot(
    ell,
    ell*theory_cl_sigma8_m2,
    label=fr"$\sigma_8$-bias: -2\%"
)


ax1.set_xscale("squareroot")
ax1.set_xticks(np.array([100, 400, 900, 1600]))
ax1.minorticks_on()
ax1.tick_params(axis="x", which="minor", length=2, width=0.8)
minor_ticks = [i*10 for i in range(1, 10)] + [i*100 for i in range(1, 21)]
ax1.xaxis.set_ticks(minor_ticks, minor=True)

fig.canvas.draw()
text_offset = ax1.yaxis.get_offset_text().get_text()
ax1.yaxis.get_offset_text().set_visible(False)

ax1.set_xlabel(r"$\ell$")
ax1.set_ylabel(r"$\ell C_\ell$" + text_offset)

# Plot the relative differences in the bottom panel
ax2.plot(
    ell,
    (theory_cl_ccl - theory_cl_ccl) / theory_cl_ccl,
    label="Fiducial"
)
ax2.plot(
    ell,
    (theory_cl_m_bias_p - theory_cl_ccl) / theory_cl_ccl,
    label=fr"$m$-bias: +{m_p:.2g}",
)
ax2.plot(
    ell,
    (theory_cl_m_bias_m - theory_cl_ccl) / theory_cl_ccl,
    label=fr"$m$-bias: {m_m:.2g}"
)
ax2.plot(
    ell,
    (theory_cl_ia - theory_cl_ccl) / theory_cl_ccl,
    label=fr"$A_{{\rm IA}}$: {a_ia:.2g}"
)
ax2.plot(
    ell,
    (theory_cl_baryons - theory_cl_ccl) / theory_cl_ccl,
    label=fr"Baryonic feedback: $\log T_{{\rm AGN}} = {log_T_AGN_fid:.1f}$",
    color='C6'
)
ax2.plot(
    ell,
    (theory_cl_sigma8_m2 - theory_cl_ccl) / theory_cl_ccl,
    label=fr"$\sigma_8$-bias: -2\%"
)

ax2.set_ylabel(r"$\Delta C_\ell / C_\ell$")
ax2.set_xlabel(r"$\ell$")
ax2.set_xlim(ell[0], ell[-1])
ax2.minorticks_on()

# Put the legend on the bottom of the figure
ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.5), ncol=2, frameon=False)

plt.savefig(snakemake.output[0], bbox_inches='tight')
plt.show()

# %%
