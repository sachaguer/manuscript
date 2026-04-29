"""
script to plot the different B modes estimator of the different experiments.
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
import pickle
from astropy.io import fits
from sp_validation.rho_tau import SquareRootScale
from matplotlib import scale as mscale
from matplotlib import ticker as mticker
import scipy.stats as stats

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

    snakemake = snakemake_interactive("plot_B_mode_experiment", workdir="../")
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
experiments = [
    "GLASS_mock",
    "DESY3",
    "KiDS-1000",
    "HSCY3"
]

dict_experiments_params = {
    "GLASS_mock": "glass",
    "DESY3": "des",
    "KiDS-1000": "kids",
    "HSCY3": "hsc"
}

dict_experiment_labels = {
    "GLASS_mock": r"\texttt{GLASS} mock",
    "DESY3": "DES Y3",
    "KiDS-1000": "KiDS-1000",
    "HSCY3": "HSC Y3"
}

# Collect cls from different experiments
experiment_cls = {}
for experiment in experiments:
    path_cls = snakemake.input[f"cl_{dict_experiments_params[experiment]}"]
    experiment_cls[experiment] = fits.getdata(path_cls)

experiment_cls_cov = {}
for experiment in experiments:
    path_cls_cov = snakemake.input[f"cov_cl_{dict_experiments_params[experiment]}"]
    experiment_cls_cov[experiment] = fits.open(path_cls_cov)

experiment_pure_eb = {}
for experiment in experiments:
    path_pure_eb = snakemake.input[f"pure_eb_{dict_experiments_params[experiment]}"]
    experiment_pure_eb[experiment] = pickle.load(open(path_pure_eb, "rb"))

experiment_cosebis = {}
for experiment in experiments:
    path_cosebis = snakemake.input[f"cosebis_{dict_experiments_params[experiment]}"]
    experiment_cosebis[experiment] = pickle.load(open(path_cosebis, "rb"))

# %%
formatter = mticker.ScalarFormatter(useMathText=True)
formatter.set_scientific(True)
formatter.set_powerlimits((-1, 1))

# %%
# Make the plot
fig, axs = plt.subplots(figsize=(8, 10), nrows=3)

#axs[0] for the power spectra
print("Power spectra")
offset = 0.2
for i, experiment in enumerate(experiments):
    print(experiment)
    data_vector = experiment_cls[experiment]
    cov = experiment_cls_cov[experiment]
    ell = data_vector["ELL"]
    cl_bb = data_vector["BB"]
    cov_bb_bb = cov["COVAR_BB_BB"].data

    # Compute the chi2
    chi2 = cl_bb.T @ np.linalg.inv(cov_bb_bb) @ cl_bb
    p_value = 1 - stats.chi2.cdf(chi2, len(cl_bb))
    print(f"Chi2: {chi2:.2f}, p-value: {p_value:.2e}")

    # Compute the jittered ell values for better visualization
    ell_widths = np.diff(ell)
    ell_widths = np.append(ell_widths, ell_widths[-1])
    # Better jittering: symmetric around original ell values
    jitter_fraction = (i - (len(experiments) - 1) / 2) * offset
    jiterred_ell = ell + jitter_fraction * ell_widths

    axs[0].errorbar(
        jiterred_ell,
        jiterred_ell*cl_bb,
        yerr=jiterred_ell*np.sqrt(np.diag(cov_bb_bb)),
        fmt='o',
        capsize=2
    )

axs[0].set_xscale("squareroot")
axs[0].set_ylim(-1e-7, 1e-7)
axs[0].axhline(0, color="k", linestyle="--", alpha=0.7)
axs[0].set_xticks(np.array([100, 400, 900, 1600]))
axs[0].minorticks_on()
axs[0].tick_params(axis="x", which="minor", length=2, width=0.8)
minor_ticks = [i*10 for i in range(1, 10)] + [i*100 for i in range(1, 21)]
axs[0].xaxis.set_ticks(minor_ticks, minor=True)
axs[0].set_xlabel(r"$\ell$")
axs[0].set_ylabel(r"$\ell C_\ell^{BB}$")

# axs[1] for the pure EB
print("Pure EB")
offset = 0.2
for i, experiment in enumerate(experiments):
    theta = experiment_pure_eb[experiment]["gg"].meanr
    xip = experiment_pure_eb[experiment]["xip_B"]
    nbins = len(theta)
    cov = experiment_pure_eb[experiment]["cov"][2*nbins:3*nbins, 2*nbins:3*nbins]

    chi2 = xip.T @ np.linalg.inv(cov) @ xip
    p_value = 1 - stats.chi2.cdf(chi2, len(xip))
    print(f"Chi2: {chi2:.2f}, p-value: {p_value:.2e}")

    # Compute the jittered theta values for better visualization
    theta_widths = np.diff(theta)
    theta_widths = np.append(theta_widths, theta_widths[-1])
    jitter_fraction = (i - (len(experiments) - 1) / 2) * offset
    jiterred_theta = theta + jitter_fraction * theta_widths

    axs[1].errorbar(
        jiterred_theta,
        jiterred_theta*xip,
        yerr=jiterred_theta*np.sqrt(np.diag(cov)),
        fmt='o',
        capsize=2,
        label=dict_experiment_labels[experiment]
    )

axs[1].set_xscale("log")
axs[1].minorticks_on()
axs[1].axhline(0, color="k", linestyle="--", alpha=0.7)
axs[1].yaxis.set_major_formatter(formatter)
# axs[2] for the COSEBIS
print("COSEBIs")
offset = 0.2
for i, experiment in enumerate(experiments):
    n = np.arange(1, 21)
    b_n = experiment_cosebis[experiment][(0.5, 300)]["Bn"]
    cov = experiment_cosebis[experiment][(0.5, 300)]["cov"][20:, 20:]

    # Compute the chi2
    chi2 = b_n.T @ np.linalg.inv(cov) @ b_n
    p_value = 1 - stats.chi2.cdf(chi2, len(b_n))
    print(f"Chi2: {chi2:.2f}, p-value: {p_value:.2e}")

    # Compute the jittered n values for better visualization
    n_widths = np.diff(n)
    n_widths = np.append(n_widths, n_widths[-1])
    jitter_fraction = (i - (len(experiments) - 1) / 2) * offset
    jiterred_n = n + jitter_fraction * n_widths

    axs[2].errorbar(
        jiterred_n,
        b_n,
        yerr=np.sqrt(np.diag(cov)),
        fmt='o',
        capsize=2,
        label=dict_experiment_labels[experiment]
    )

# Put tick labels for the x axis only odd integers and minorticks on even values
axs[2].set_xticks(np.arange(1, 21, 2))
axs[2].set_xticks(np.arange(1, 21), minor=True)
axs[2].axhline(0, color="k", linestyle="--", alpha=0.7)

# Draw the figure and extract the text
fig.canvas.draw()

text_offset_axis = axs[0].yaxis.get_offset_text().get_text()
axs[0].yaxis.get_offset_text().set_visible(False)
axs[0].set_xlabel(r"$\ell$")
axs[0].set_ylabel(rf"$\ell C_\ell^{{BB}}$ {text_offset_axis}")

text_offset_axis = axs[1].yaxis.get_offset_text().get_text()
axs[1].yaxis.get_offset_text().set_visible(False)
axs[1].set_xlabel(r"$\vartheta$ [arcmin]")
axs[1].set_ylabel(rf"$\vartheta \xi^B_+(\vartheta)$ {text_offset_axis}")

text_offset_axis = axs[2].yaxis.get_offset_text().get_text()
axs[2].yaxis.get_offset_text().set_visible(False)
axs[2].set_xlabel(r"COSEBIs mode $n$")
axs[2].set_ylabel(rf"$B_n$ {text_offset_axis}")

# Add the legend at the bottom of the figure
handles, labels = axs[1].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=14, bbox_to_anchor=(0.5, -0.03), frameon=False)

plt.savefig(snakemake.output[0], bbox_inches='tight')
plt.show()


# %%
