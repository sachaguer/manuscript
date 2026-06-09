"""
Script to produce plot of galaxy-PSF correlations using Euclid TR1.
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
from getdist import plots, MCSamples
from tqdm import tqdm
import pickle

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

    snakemake = snakemake_interactive("euclid_TR1_psf_diagnostics", workdir="../")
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
# Define useful functions
def build_rho_matrix_vectorized(rhos):
    """
    Vectorized version for input shape: (nexamples, nrho_stats, n_bins)
    Output shape: (nexamples, 4 * n_bins, 4)
    """
    nexamples, nrho_stats, n_bins = rhos.shape
    n_thetas = n_bins  # Based on your loop: len(rhos[0]) implies iterating over the last dim
    
    # Initialize output array
    # Original output: (4 * n_thetas, 4) -> New output: (nexamples, 4 * n_thetas, 4)
    rho_matrix = np.zeros((nexamples, 4 * n_thetas, 4), dtype=rhos.dtype)
    
    # Create row indices for the output matrix (0 to 4*n_thetas - 1)
    # We will split these into 4 blocks of size n_thetas
    idx = np.arange(n_thetas)
    
    # --- Block 1: rows 0 to n_thetas-1 ---
    # Maps from rhos[:, [0, 2, 5, 7], i]
    rho_matrix[:, idx, 0] = rhos[:, 0, idx]
    rho_matrix[:, idx, 1] = rhos[:, 2, idx]
    rho_matrix[:, idx, 2] = rhos[:, 5, idx]
    rho_matrix[:, idx, 3] = rhos[:, 7, idx]
    
    # --- Block 2: rows n_thetas to 2*n_thetas-1 ---
    # Maps from rhos[:, [2, 1, 4, 8], i]
    offset = n_thetas
    rho_matrix[:, idx + offset, 0] = rhos[:, 2, idx]
    rho_matrix[:, idx + offset, 1] = rhos[:, 1, idx]
    rho_matrix[:, idx + offset, 2] = rhos[:, 4, idx]
    rho_matrix[:, idx + offset, 3] = rhos[:, 8, idx]
    
    # --- Block 3: rows 2*n_thetas to 3*n_thetas-1 ---
    # Maps from rhos[:, [5, 4, 3, 9], i]
    offset = 2 * n_thetas
    rho_matrix[:, idx + offset, 0] = rhos[:, 5, idx]
    rho_matrix[:, idx + offset, 1] = rhos[:, 4, idx]
    rho_matrix[:, idx + offset, 2] = rhos[:, 3, idx]
    rho_matrix[:, idx + offset, 3] = rhos[:, 9, idx]
    
    # --- Block 4: rows 3*n_thetas to 4*n_thetas-1 ---
    # Maps from rhos[:, [7, 8, 9, 6], i]
    offset = 3 * n_thetas
    rho_matrix[:, idx + offset, 0] = rhos[:, 7, idx]
    rho_matrix[:, idx + offset, 1] = rhos[:, 8, idx]
    rho_matrix[:, idx + offset, 2] = rhos[:, 9, idx]
    rho_matrix[:, idx + offset, 3] = rhos[:, 6, idx]
    
    return rho_matrix

# %%
# Load the inputs
theta = np.load(snakemake.input.theta)
nbins = theta.shape[0]
rho_mean = np.load(snakemake.input.rho)
tau_mean = np.load(snakemake.input.tau)
tau_mean_corrected = np.load(snakemake.input.tau_corrected)
cov_rho = np.load(snakemake.input.cov_rho)
cov_tau = np.load(snakemake.input.cov_tau)
cov_tau_corrected = np.load(snakemake.input.cov_tau_corrected)


# %%
# Estimate the best fit parameters and their uncertainties
rho_samples = np.random.multivariate_normal(rho_mean, cov_rho, size=10_000)
rho_samples = rho_samples.reshape((-1, 10, nbins))

rho_matrix_samples = build_rho_matrix_vectorized(rho_samples)
tau_samples = np.random.multivariate_normal(tau_mean, cov_tau, size=10_000)
inv_cov = np.linalg.inv(cov_tau)

for i in tqdm(range(10_000)):
    rho_matrix = rho_matrix_samples[i]
    tau_sample = tau_samples[i]
    if i == 0:
        param_samples = (
            np.linalg.inv(rho_matrix.T @ inv_cov@ rho_matrix)
            @ rho_matrix.T
            @ inv_cov
            @ tau_sample
        )
    else:
        param_samples = np.vstack(
            (
                param_samples,
                np.linalg.inv(rho_matrix.T @ inv_cov @ rho_matrix)
                @ rho_matrix.T
                @ inv_cov
                @ tau_sample,
            )
        )
# %%
# Do the same for the corrected tau
tau_samples_corrected = np.random.multivariate_normal(tau_mean_corrected, cov_tau_corrected, size=10_000)
inv_cov_corrected = np.linalg.inv(cov_tau_corrected)

for i in tqdm(range(10_000)):
    rho_matrix = rho_matrix_samples[i]
    tau_sample_corrected = tau_samples_corrected[i]
    if i == 0:
        param_samples_corrected = (
            np.linalg.inv(rho_matrix.T @ inv_cov_corrected @ rho_matrix)
            @ rho_matrix.T
            @ inv_cov_corrected
            @ tau_sample_corrected
        )
    else:
        param_samples_corrected = np.vstack(
            (
                param_samples_corrected,
                np.linalg.inv(rho_matrix.T @ inv_cov_corrected @ rho_matrix)
                @ rho_matrix.T
                @ inv_cov_corrected
                @ tau_sample_corrected,
            )
        )


# %%
# Create  the getdist MCSamples objects and the contour plot
param_names = ['alpha', 'beta', 'eta', 'm']
labels = [r'\alpha', r'\beta', r'\eta', r'm_{\rm det}']

samples = MCSamples(
    samples=param_samples,
    names=param_names,
    labels=labels,
    label="LensMC uncorrected",
)
samples_corrected = MCSamples(
    samples=param_samples_corrected,
    names=param_names,
    labels=labels,
    label="LensMC corrected",
)
g = plots.get_subplot_plotter()

g.settings.legend_fontsize = 18
g.settings.axes_fontsize = 18
g.settings.axes_labelsize = 20

g.triangle_plot(
    [samples, samples_corrected],
    filled=True,
    contour_colors=["C2", "C0"],
)

g.export("figures/chap4/euclid_psf_diagnostics_contours.pdf")
plt.show()

# %%
# Compute prediction for tau_stats and overplot to asses goodness of fit
rho_matrix = build_rho_matrix_vectorized(rho_mean.reshape(1, 10, nbins))[0]

# Loop on all the samples and get the tau-stats
tau_pred_samples = np.array([rho_matrix @ param_sample for param_sample in tqdm(param_samples)])

# Take the best fit
best_fit = np.mean(param_samples, axis=0)
tau_pred_best_fit = rho_matrix @ best_fit

# Compute the overall chi2 and for each statistic
chi2 = (tau_mean - tau_pred_best_fit).T @ inv_cov @ (tau_mean - tau_pred_best_fit)

cov_tau_0_tau_0 = cov_tau[0*nbins:1*nbins, 0*nbins:1*nbins]
chi2_tau_0 = (tau_mean[0*nbins:1*nbins] - tau_pred_best_fit[0*nbins:1*nbins]).T @ np.linalg.inv(cov_tau_0_tau_0) @ (tau_mean[0*nbins:1*nbins] - tau_pred_best_fit[0*nbins:1*nbins])
cov_tau_2_tau_2 = cov_tau[1*nbins:2*nbins, 1*nbins:2*nbins]
chi2_tau_2 = (tau_mean[1*nbins:2*nbins] - tau_pred_best_fit[1*nbins:2*nbins]).T @ np.linalg.inv(cov_tau_2_tau_2) @ (tau_mean[1*nbins:2*nbins] - tau_pred_best_fit[1*nbins:2*nbins])
cov_tau_5_tau_5 = cov_tau[2*nbins:3*nbins, 2*nbins:3*nbins]
chi2_tau_5 = (tau_mean[2*nbins:3*nbins] - tau_pred_best_fit[2*nbins:3*nbins]).T @ np.linalg.inv(cov_tau_5_tau_5) @ (tau_mean[2*nbins:3*nbins] - tau_pred_best_fit[2*nbins:3*nbins])
cov_tau_6_tau_6 = cov_tau[3*nbins:4*nbins, 3*nbins:4*nbins]
chi2_tau_6 = (tau_mean[3*nbins:4*nbins] - tau_pred_best_fit[3*nbins:4*nbins]).T @ np.linalg.inv(cov_tau_6_tau_6) @ (tau_mean[3*nbins:4*nbins] - tau_pred_best_fit[3*nbins:4*nbins])

# %%
# Plot everything together
# Title and legend labels
e_obs = r"e^\mathrm{obs}"
e_psf = r"e^\mathrm{p}"
delta_e_psf = r"\delta e^\mathrm{p}"
delta_T_psf = r"\delta T^\mathrm{p}"
camera_shear = r"0_{\rm det}"

titles = [
    rf"$\tau_0(\vartheta) = \langle {e_obs} {e_psf} \rangle$",
    rf"$\tau_2(\vartheta) = \langle {e_obs} {delta_e_psf} \rangle$",
    rf"$\tau_5(\vartheta) = \langle {e_obs} {delta_T_psf} \rangle$",
    rf"$\tau_6(\vartheta) = \langle {e_obs} {camera_shear} \rangle$",
]

y_labels = [
    r"$\tau_0(\vartheta)$",
    r"$\tau_2(\vartheta)$",
    r"$\tau_5(\vartheta)$",
    r"$\tau_6(\vartheta)$",
]

dict_index_tau = {
    0: "tau_0",
    1: "tau_2",
    2: "tau_5",
    3: "tau_6",
}

tau_quantiles = np.percentile(tau_pred_samples, [16, 50, 84], axis=0)
tau_low = tau_quantiles[0]
tau_median = tau_quantiles[1]
tau_high = tau_quantiles[2]

fig = plt.figure(figsize=(10, 10))

plt.subplot(221)

plt.errorbar(
    theta,
    tau_mean[0*nbins:1*nbins],
    yerr=np.sqrt(np.diag(cov_tau)[0*nbins:1*nbins]),
    fmt="o",
    color='C1'
)

plt.plot(
    theta,
    tau_median[0*nbins:1*nbins],
    label=r"$\chi^2 = {:.2f}$".format(chi2_tau_0),
    color='C0'
)
plt.plot(
    theta,
    tau_low[0*nbins:1*nbins],
    color='C0',
    linestyle="--",
    alpha=0.5,
)
plt.plot(
    theta,
    tau_high[0*nbins:1*nbins],
    color='C0',
    linestyle="--",
    alpha=0.5,
)
plt.fill_between(
    theta,
    tau_low[0*nbins:1*nbins],
    tau_high[0*nbins:1*nbins],
    color='C0',
    alpha=0.2,
)
fig.canvas.draw()
ax = plt.gca()
text_offset = ax.yaxis.get_offset_text().get_text()
ax.yaxis.get_offset_text().set_visible(False)
ax.tick_params(axis='both', which='major', labelsize=16)
ax.tick_params(axis='both', which='minor', labelsize=16)

plt.xscale("log")
plt.xlabel(r"$\vartheta$ (arcmin)", fontsize=18)
plt.ylabel(y_labels[0]+text_offset, fontsize=18)
plt.title(titles[0], fontsize=18)
plt.legend(fontsize=16)

plt.subplot(222)

plt.errorbar(
    theta,
    tau_mean[1*nbins:2*nbins],
    yerr=np.sqrt(np.diag(cov_tau)[1*nbins:2*nbins]),
    fmt="o",
    color='C1'
)
plt.plot(
    theta,
    tau_median[1*nbins:2*nbins],
    label=r"$\chi^2 = {:.2f}$".format(chi2_tau_2),
    color='C0'
)
plt.plot(
    theta,
    tau_low[1*nbins:2*nbins],
    color='C0',
    linestyle="--",
    alpha=0.5,
)
plt.plot(
    theta,
    tau_high[1*nbins:2*nbins],
    color='C0',
    linestyle="--",
    alpha=0.5,
)
plt.fill_between(
    theta,
    tau_low[1*nbins:2*nbins],
    tau_high[1*nbins:2*nbins],
    color='C0',
    alpha=0.2,
)
plt.xscale("log")
plt.xlabel(r"$\vartheta$ (arcmin)", fontsize=18)
plt.title(titles[1], fontsize=18)
fig.canvas.draw()
ax = plt.gca()
text_offset = ax.yaxis.get_offset_text().get_text()
ax.yaxis.get_offset_text().set_visible(False)
ax.tick_params(axis='both', which='major', labelsize=16)
ax.tick_params(axis='both', which='minor', labelsize=16)
plt.ylabel(y_labels[1]+text_offset, fontsize=18)
plt.legend(fontsize=16)

plt.subplot(223)

plt.errorbar(
    theta,
    tau_mean[2*nbins:3*nbins],
    yerr=np.sqrt(np.diag(cov_tau)[2*nbins:3*nbins]),
    fmt="o",
    label="LensMC uncorrected",
    color='C1'
)
plt.plot(
    theta,
    tau_median[2*nbins:3*nbins],
    label=r"$\chi^2 = {:.2f}$".format(chi2_tau_5),
    color='C0'
)
plt.plot(
    theta,
    tau_low[2*nbins:3*nbins],
    color='C0',
    linestyle="--",
    alpha=0.5,
)
plt.plot(
    theta,
    tau_high[2*nbins:3*nbins],
    color='C0',
    linestyle="--",
    alpha=0.5,
)
plt.fill_between(
    theta,
    tau_low[2*nbins:3*nbins],
    tau_high[2*nbins:3*nbins],
    color='C0',
    alpha=0.2,
)
plt.xscale("log")
plt.xlabel(r"$\vartheta$ (arcmin)", fontsize=18)
plt.title(titles[2], fontsize=16)
fig.canvas.draw()
ax = plt.gca()
text_offset = ax.yaxis.get_offset_text().get_text()
ax.yaxis.get_offset_text().set_visible(False)
ax.tick_params(axis='both', which='major', labelsize=16)
ax.tick_params(axis='both', which='minor', labelsize=16)
plt.ylabel(y_labels[2]+text_offset, fontsize=18)
plt.legend(fontsize=16)

plt.subplot(224)

plt.errorbar(
    theta,
    tau_mean[3*nbins:4*nbins],
    yerr=np.sqrt(np.diag(cov_tau)[3*nbins:4*nbins]),
    fmt="o",
    color='C1'
)
plt.plot(
    theta,
    tau_median[3*nbins:4*nbins],
    label=r"$\chi^2 = {:.2f}$".format(chi2_tau_6),
    color='C0'
)
plt.plot(
    theta,
    tau_low[3*nbins:4*nbins],
    color='C0',
    linestyle="--",
    alpha=0.5,
)
plt.plot(
    theta,
    tau_high[3*nbins:4*nbins],
    color='C0',
    linestyle="--",
    alpha=0.5,
)
plt.fill_between(
    theta,
    tau_low[3*nbins:4*nbins],
    tau_high[3*nbins:4*nbins],
    color='C0',
    alpha=0.2,
)
plt.xscale("log")
plt.xlabel(r"$\vartheta$ (arcmin)")
plt.title(titles[3], fontsize=18)
fig.canvas.draw()
ax = plt.gca()
text_offset = ax.yaxis.get_offset_text().get_text()
ax.yaxis.get_offset_text().set_visible(False)
ax.tick_params(axis='both', which='major', labelsize=16)
ax.tick_params(axis='both', which='minor', labelsize=16)
plt.ylabel(y_labels[3]+text_offset, fontsize=18)
plt.legend(fontsize=16)

plt.suptitle("Global $\chi^2 = {:.2f}$".format(chi2), fontsize=18)

plt.tight_layout()
plt.savefig("figures/chap4/euclid_psf_diagnostics_best_fit.pdf")
plt.show()

# %%
# Load the rho_stats
theta_fine = np.load(snakemake.input.theta_fine)
rho_0 = np.load(snakemake.input.rho_0)
rho_1 = np.load(snakemake.input.rho_1)
rho_2 = np.load(snakemake.input.rho_2)
rho_3 = np.load(snakemake.input.rho_3)
rho_4 = np.load(snakemake.input.rho_4)
rho_5 = np.load(snakemake.input.rho_5)
rho_6 = np.load(snakemake.input.rho_6)
rho_7 = np.load(snakemake.input.rho_7)
rho_8 = np.load(snakemake.input.rho_8)
rho_9 = np.load(snakemake.input.rho_9)

# Plot the xi_sys prediction
rhos = {
    0: {
        "rho": rho_0,
        "factor_a": r"\alpha",
        "factor_b": r"\alpha"
    },
    1: {
        "rho": rho_1,
        "factor_a": r"\beta",
        "factor_b": r"\beta"
    },
    2: {
        "rho": rho_2,
        "factor_a": r"\alpha",
        "factor_b": r"\beta"
    },
    3: {
        "rho": rho_3,
        "factor_a": r"\eta",
        "factor_b": r"\eta"
    },
    4: {
        "rho": rho_4,
        "factor_a": r"\beta",
        "factor_b": r"\eta"
    },
    5: {
        "rho": rho_5,
        "factor_a": r"\alpha",
        "factor_b": r"\eta"
    },
    6: {
        "rho": rho_6,
        "factor_a": r"m_{\rm det}",
        "factor_b": r"m_{\rm det}"
    },
    7: {
        "rho": rho_7,
        "factor_a": r"m_{\rm det}",
        "factor_b": r"\alpha"
    },
    8: {
        "rho": rho_8,
        "factor_a": r"m_{\rm det}",
        "factor_b": r"\beta"
    },
    9: {
        "rho": rho_9,
        "factor_a": r"m_{\rm det}",
        "factor_b": r"\eta"
    }
}

def plot_terms(alpha, beta, eta, m_det, theta, rhos, savefile=None):
    plt.figure(figsize=(8, 6))

    factor_map = {
        r"\alpha": alpha,
        r"\beta": beta,
        r"\eta": eta,
        r"m_{\rm det}": m_det
    }


    for i in range(10):
        rho_info = rhos[i]
        rho = rho_info["rho"]
        factor_a = factor_map.get(rho_info["factor_a"])
        factor_b = factor_map.get(rho_info["factor_b"])
        prefactor = 1 if rho_info["factor_a"] == rho_info["factor_b"] else 2

        if i == 0:
            all_contributions = prefactor*factor_a*factor_b*rho
        else:
            all_contributions += prefactor*factor_a*factor_b*rho

        if np.any(factor_a*factor_b*rho > 0):
            plt.plot(
                theta,
                prefactor*factor_a*factor_b*rho,
                label=rf"$\langle {rho_info['factor_a']} \times {rho_info['factor_b']} \rangle$",
                alpha = 0.5
            )
        else:
            plt.plot(
                theta,
                -prefactor*factor_a*factor_b*rho,
                label=rf"$-\langle {rho_info['factor_a']} \times {rho_info['factor_b']} \rangle$",
                alpha = 0.5,
                linestyle='--'
            )

    plt.plot(
        theta,
        all_contributions,
        label=r"$\sum$",
        color="k",
        linestyle="--",
        alpha=0.7
    )

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(r"$\vartheta$ (arcmin)", fontsize=18)
    plt.ylabel(r"$\xi_{\rm sys}(\vartheta)$", fontsize=18)
    plt.title(
        rf"$\alpha = {alpha:.3g}$, $\beta = {beta:.3g}$, $\eta = {eta:.3g}$, $m_{{det}} = {m_det:.3g}$",
        fontsize=18
    )
    ax = plt.gca()
    ax.tick_params(axis='both', which='major', labelsize=16)
    ax.tick_params(axis='both', which='minor', labelsize=16)
    plt.legend(ncols=3, fontsize=16)
    if savefile is not None:
        plt.savefig(savefile)

    plt.show()

# %%
# Run the plot
best_fit_alpha, best_fit_beta, best_fit_eta, best_fit_m_det = best_fit

plot_terms(
    best_fit_alpha,
    best_fit_beta,
    best_fit_eta,
    best_fit_m_det,
    theta_fine,
    rhos,
    savefile="figures/chap4/euclid_psf_diagnostics_xi_sys.pdf"
)

# %%
# run the cosebis sys plot

# Load the cosebis
cosebis_rho_0 = pickle.load(open(snakemake.input.cosebis_rho_0, "rb"))
cosebis_rho_1 = pickle.load(open(snakemake.input.cosebis_rho_1, "rb"))
cosebis_rho_2 = pickle.load(open(snakemake.input.cosebis_rho_2, "rb"))
cosebis_rho_3 = pickle.load(open(snakemake.input.cosebis_rho_3, "rb"))
cosebis_rho_4 = pickle.load(open(snakemake.input.cosebis_rho_4, "rb"))
cosebis_rho_5 = pickle.load(open(snakemake.input.cosebis_rho_5, "rb"))
cosebis_rho_6 = pickle.load(open(snakemake.input.cosebis_rho_6, "rb"))
cosebis_rho_7 = pickle.load(open(snakemake.input.cosebis_rho_7, "rb"))
cosebis_rho_8 = pickle.load(open(snakemake.input.cosebis_rho_8, "rb"))
cosebis_rho_9 = pickle.load(open(snakemake.input.cosebis_rho_9, "rb"))

# Create the dict with the informations
cosebi_rhos = {
    0: {
        "rho": cosebis_rho_0,
        "factor_a": r"\alpha",
        "factor_b": r"\alpha"
    },
    1: {
        "rho": cosebis_rho_1,
        "factor_a": r"\beta",
        "factor_b": r"\beta"
    },
    2: {
        "rho": cosebis_rho_2,
        "factor_a": r"\alpha",
        "factor_b": r"\beta"
    },
    3: {
        "rho": cosebis_rho_3,
        "factor_a": r"\eta",
        "factor_b": r"\eta"
    },
    4: {
        "rho": cosebis_rho_4,
        "factor_a": r"\beta",
        "factor_b": r"\eta"
    },
    5: {
        "rho": cosebis_rho_5,
        "factor_a": r"\alpha",
        "factor_b": r"\eta"
    },
    6: {
        "rho": cosebis_rho_6,
        "factor_a": r"m_{\rm det}",
        "factor_b": r"m_{\rm det}"
    },
    7: {
        "rho": cosebis_rho_7,
        "factor_a": r"m_{\rm det}",
        "factor_b": r"\alpha"
    },
    8: {
        "rho": cosebis_rho_8,
        "factor_a": r"m_{\rm det}",
        "factor_b": r"\beta"
    },
    9: {
        "rho": cosebis_rho_9,
        "factor_a": r"m_{\rm det}",
        "factor_b": r"\eta"
    }
}

def plot_cosebi_terms(alpha, beta, eta, m_det, cosebi_rhos, scale_cut, savefile=None):
    fig = plt.figure(figsize=(8, 10))

    factor_map = {
        r"\alpha": alpha,
        r"\beta": beta,
        r"\eta": eta,
        r"m_{\rm det}": m_det
    }

    plt.subplot(211)

    for i in range(10):
        rho_info = cosebi_rhos[i]
        rho = rho_info["rho"]
        factor_a = factor_map.get(rho_info["factor_a"])
        factor_b = factor_map.get(rho_info["factor_b"])
        prefactor = 1 if rho_info["factor_a"] == rho_info["factor_b"] else 2

        contribution = prefactor*factor_a*factor_b*rho[scale_cut]['En']

        plt.plot(
            range(1, len(contribution)+1),
            contribution,
            label=rf"$\langle {rho_info['factor_a']} \times {rho_info['factor_b']} \rangle$",
            alpha = 0.5
        )

    all_contributions = sum(
        (1 + (rho_info["factor_a"]==rho_info["factor_b"])) * factor_map.get(rho_info["factor_a"])*factor_map.get(rho_info["factor_b"])*rho_info["rho"][scale_cut]['En']
        for i, rho_info in cosebi_rhos.items()
    )

    plt.plot(
        range(1, len(all_contributions)+1),
        all_contributions,
        label=r"$\sum$",
        color="k",
        linestyle="--"
    )

    plt.xlabel(r"$n$", fontsize=18)
    plt.title(
        rf"$\alpha = {alpha:.3g}$, $\beta = {beta:.3g}$, $\eta = {eta:.3g}$, $m_{{det}} = {m_det:.3g}$, $\theta \in [{scale_cut[0]}, {scale_cut[1]}]$",
        fontsize=18
    )
    fig.canvas.draw()
    ax = plt.gca()
    text_offset = ax.yaxis.get_offset_text().get_text()
    ax.yaxis.get_offset_text().set_visible(False)
    ax.set_ylabel(r"$E_n$"+ text_offset, fontsize=18)
    ax.tick_params(axis='both', which='major', labelsize=16)
    ax.tick_params(axis='both', which='minor', labelsize=16)

    plt.subplot(212)

    for i in range(10):
        rho_info = cosebi_rhos[i]
        rho = rho_info["rho"]
        factor_a = factor_map.get(rho_info["factor_a"])
        factor_b = factor_map.get(rho_info["factor_b"])
        prefactor = 1 if rho_info["factor_a"] == rho_info["factor_b"] else 2

        contribution = prefactor*factor_a*factor_b*rho[scale_cut]['Bn']

        plt.plot(
            range(1, len(contribution)+1),
            contribution,
            label=rf"$\langle {rho_info['factor_a']} \times {rho_info['factor_b']} \rangle$",
            alpha = 0.5
        )

    all_contributions = sum(
        (1 + (rho_info["factor_a"] == rho_info["factor_b"])) * factor_map.get(rho_info["factor_a"])*factor_map.get(rho_info["factor_b"])*rho_info["rho"][scale_cut]['Bn']
        for i, rho_info in cosebi_rhos.items()
    )

    plt.plot(
        range(1, len(all_contributions)+1),
        all_contributions,
        label=r"$\sum$",
        color="k",
        linestyle="--"
    )

    plt.xlabel(r"$n$", fontsize=18)
    fig.canvas.draw()
    ax = plt.gca()
    text_offset = ax.yaxis.get_offset_text().get_text()
    ax.yaxis.get_offset_text().set_visible(False)
    ax.set_ylabel(r"$B_n$"+ text_offset, fontsize=18)
    ax.tick_params(axis='both', which='major', labelsize=16)
    ax.tick_params(axis='both', which='minor', labelsize=16)
    plt.legend(ncol=3, bbox_to_anchor=(0.5, -0.15), loc="upper center", fontsize=18)

    if savefile is not None:
        plt.savefig(savefile)
    plt.show()

# %%
best_fit_alpha, best_fit_beta, best_fit_eta, best_fit_m_det = best_fit
scale_cut = (0.5, 300)

plot_cosebi_terms(
    alpha=best_fit_alpha,
    beta=best_fit_beta,
    eta=best_fit_eta,
    m_det=best_fit_m_det,
    cosebi_rhos=cosebi_rhos,
    scale_cut=scale_cut,
    savefile="figures/chap4/euclid_psf_diagnostics_cosebis_sys.pdf"
)
# %%
