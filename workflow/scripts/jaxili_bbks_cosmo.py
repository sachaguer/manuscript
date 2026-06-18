"""
Script to produce the corner plot for the BBKS cosmological toy model.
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
import jax
import jax.numpy as jnp
from getdist import plots, MCSamples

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

    snakemake = snakemake_interactive("jaxili_bbks_cosmo", workdir="../")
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
# Useful quantities
N = 32
L = 1.0  # box size
# The following parameters will be our fiducial values
A_s = 6e-9  # power spectrum normalisation, arbitrary units
n_s = 0.96  # spectral index
f_NL = 2000.0  # non-linear coupling parameter
D1 = 1.732e7  # growth factor of fluctuations at z=0, arbitrary units

A_s_scale = 6e-9
f_NL_scale = 2e3
mu_A_s = 0.9 * A_s_scale
sigma_A_s = 0.1 * A_s_scale
mu_n_s = 0.95
sigma_n_s = 0.01
mu_f_NL = 0.75 * f_NL_scale
sigma_f_NL = 0.25 * f_NL_scale

#Define helper functions

def A_s_from_theta(theta):
    """
    Extract A_s from the flat theta.
    """
    return theta[0] * A_s_scale


def n_s_from_theta(theta):
    """
    Extract n_s from the flat theta.
    """
    return theta[1]


def f_NL_from_theta(theta):
    """
    Extract f_NL from the flat theta.
    """
    return theta[2] * f_NL_scale


def field_from_theta(theta):
    """
    Extract the field from the flat theta.
    """
    return theta[3:].reshape((N, N))


def unpack_theta(theta):
    """
    Helper for unpacking the flat theta into params and field for debugging etc.
    """
    A_s = A_s_from_theta(theta)
    n_s = n_s_from_theta(theta)
    f_NL = f_NL_from_theta(theta)
    field = field_from_theta(theta)
    return A_s, n_s, f_NL, field


def pack_theta(A_s, n_s, f_NL, field):
    """
    Helper for packing the params and field into a flat theta.
    """
    theta = jnp.concatenate(
        (jnp.array([A_s / A_s_scale, n_s, f_NL / f_NL_scale]), field.flatten())
    )
    return theta

def unpack_cosmo(theta):
    """
    Helper for unpacking the flat theta into params for debugging etc.
    """
    A_s = theta[0]
    n_s = theta[1]
    f_NL = theta[2]
    return A_s, n_s, f_NL

def pack_cosmo(A_s, n_s, f_NL):
    """
    Helper for packing the params into a flat theta.
    """
    theta = jnp.concatenate(
        jnp.array([A_s, n_s, f_NL])
    )
    return theta

# %%
explicit_samples = np.load("data/jaxili/samples_chain_hmc_other_real.npy", allow_pickle=True).item()

N_chains = 5
explicit_samples = jnp.concatenate([explicit_samples[c] for c in range(N_chains)], axis=0)

A_s_explicit = jax.vmap(A_s_from_theta)(explicit_samples)
n_s_explicit = jax.vmap(n_s_from_theta)(explicit_samples)
f_NL_explicit = jax.vmap(f_NL_from_theta)(explicit_samples)

np.save("data/jaxili/samples_chain_hmc_other_real.npy", jnp.stack([A_s_explicit, n_s_explicit, f_NL_explicit], axis=1))
# %%
# Load the HMC samples
samples_explicit = np.load(
    "data/jaxili/samples_chain_hmc_other_real.npy"
)
samples_sbi_mse = np.load(
    "data/jaxili/samples_chain_sbi_mse_other_real.npy"
)
samples_sbi_vmim = np.load(
    "data/jaxili/samples_chain_sbi_vmim_other_real.npy"
)

# Draw samples from the prior
num_prior_samples = 10000
prior_samples = np.random.multivariate_normal(
    mean=[mu_A_s, mu_n_s, mu_f_NL],
    cov=np.diag([sigma_A_s**2, sigma_n_s**2, sigma_f_NL**2]),
    size=num_prior_samples
)

# %%
# Create the getdist MCSamples objects
names = ['x0', 'x1', 'x2']
labels = [r"$A_{\rm s}$", r"$n_{\rm s}$", r"$f_{\rm NL}$"]

samples_explicit_gd = MCSamples(
    samples=samples_explicit[:, :3],
    names=names,
    labels=labels,
)
samples_sbi_mse_gd = MCSamples(
    samples=samples_sbi_mse[:, :3],
    names=names,
    labels=labels,
)
samples_sbi_vmim_gd = MCSamples(
    samples=samples_sbi_vmim[:, :3],
    names=names,
    labels=labels,
)
prior_samples_gd = MCSamples(
    samples=prior_samples,
    names=names,
    labels=labels,
)

# %%
# Make the plot
g = plots.get_subplot_plotter()

g.triangle_plot(
    [samples_sbi_mse_gd, samples_sbi_vmim_gd, samples_explicit_gd, prior_samples_gd],
    filled=[True, True, True, False],
    contour_colors=["C0", "C1", "C2", "C3"],
    legend_labels=["ILI MSE", "ILI VMIM", "HMC", "Prior"],
    legend_loc="upper right",
    markers={
        "x0": A_s,
        "x1": n_s,
        "x2": f_NL,
    }
)

g.export(snakemake.output[0])
plt.show()

# %%
