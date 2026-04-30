"""
Script to illustrate the Bayesian inference framework.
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
from scipy.stats import stats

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

    snakemake = snakemake_interactive("plot_illustration_bayesian_inference", workdir="../")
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
# Draw samples from a 2D Gaussian distribution
mean = [0, 0]
cov = [[1, 0.8], [0.8, 1]]
size = 5_000
seed = 42
np.random.seed(seed)
x, omega = np.random.multivariate_normal(mean, cov, size).T

# Parameter marginalisation
omega_o = 1.5
# Data marginalisation
x_o = -1.0

# --- Conditional sampling: keep samples where x ≈ x_o ---
epsilon = 0.2  # bandwidth / tolerance
mask = np.abs(x - x_o) < epsilon
omega_given_x_o = omega[mask]

print(f"Samples kept: {mask.sum()} / {size}  (ε={epsilon})")

# --- Conditional sampling: keep samples where omega ≈ omega_o ---
mask = np.abs(omega - omega_o) < epsilon
x_given_omega_o = x[mask]
print(f"Samples kept: {mask.sum()} / {size}  (ε={epsilon})")

# %%
# Plot the samples and the contours of the distribution
plt.figure(figsize=(8, 6))

# Plot the 2D distribution with 1D marginal along both direction for omega__0 and x_0
g = sns.JointGrid(x=x, y=omega, space=0)
g.plot_joint(sns.scatterplot, s=2, alpha=0.5)
g.plot_joint(sns.kdeplot, levels=5)
sns.kdeplot(x=omega, fill=True, color='C1', ax=g.ax_marg_x)
sns.kdeplot(y=x, fill=True, color='C2', ax=g.ax_marg_y)

# Add marginalisation along x and omega
sns.kdeplot(x=omega_given_x_o, fill=True, color='C7', ax=g.ax_marg_x, label=r"$p(\omega \, | \, x = x_0)$")
sns.kdeplot(y=x_given_omega_o, fill=True, color='C3', ax=g.ax_marg_y, label=r"$p(x \, | \, \omega = \omega_0)$")

# Add texts
g.ax_joint.text(
    -2.5, 2.5, r"$p(x, \omega)$", color='C0', fontsize=20
)
g.ax_joint.text(
    omega_o + 0.1, g.ax_joint.get_ylim()[0] + 0.1, r"$\omega = \omega_0$", color='C3', fontsize=15, va='bottom', ha='left'
)
g.ax_joint.text(
    g.ax_joint.get_xlim()[0]+0.1, x_o + 0.1, r"$x = x_0$", color='C7', fontsize=15, va='bottom', ha='left'
)
g.ax_marg_x.text(
    0.58, 0.5, r"$p(\omega)$", color='C1', fontsize=15, transform=g.ax_marg_x.transAxes
)
g.ax_marg_y.text(
    0.5, 0.4, r"$p(x)$", color='C2', fontsize=15, transform=g.ax_marg_y.transAxes
)
g.ax_marg_x.text(
    0., 0.3, r"$p(\omega \, | \, x = x_0)$", color='C7', fontsize=15, transform=g.ax_marg_x.transAxes
)
g.ax_marg_y.text(
    0.5, 0.75, r"$p(x \, | \, \omega = \omega_0)$", color='C3', fontsize=15, transform=g.ax_marg_y.transAxes
)

# Extract the joint ax
ax_joint = g.ax_joint

# Plot the vertical and horizontal lines for the marginalisation
ax_joint.axvline(omega_o, color='C3', linestyle='--')
ax_joint.axhline(x_o, color='C7', linestyle='--')

# Setup the legend
ax_joint.set_xlabel(r"Parameter $\omega$")
ax_joint.set_ylabel(r"Data $x$")

# Turn off the ticks
g.ax_marg_x.set_xticks([])
g.ax_marg_y.set_yticks([])
ax_joint.set_xticks([])
ax_joint.set_yticks([])

plt.savefig(snakemake.output[0], bbox_inches='tight')
plt.show()
# %%
