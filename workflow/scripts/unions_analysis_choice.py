"""
Script to generate plots showing how galaxy-PSF correlations helped in the analysis choices
Author: Sacha Guerrini
"""
# %%
# if interactive
import os
import sys
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import seaborn as sns

# Your Import here
from shear_psf_leakage.rho_tau_stat import RhoStat,TauStat, PSFErrorFit
import treecorr
from getdist import plots, MCSamples
from astropy.io import fits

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

    snakemake = snakemake_interactive("unions_analysis_choice", workdir="../")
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
versions = [
    "SP_v1.4.5_leak_corr",
    "SP_v1.4.6.3_leak_corr",
    "SP_v1.4.8_leak_corr"
]

dict_label = {
    "SP_v1.4.5_leak_corr": "Initial",
    "SP_v1.4.6.3_leak_corr": "Size cuts (fiducial)",
    "SP_v1.4.8_leak_corr": "Masked"
}

data_path = "data/chap4/"

# %%
# Inference of the xi_sys parameters
sep_units = 'arcmin'
coord_units = 'degrees'
theta_min = 1.0
theta_max = 250
nbins = 20


TreeCorrConfig_xi = {
    'min_sep': theta_min,
    'max_sep': theta_max,
    'sep_units': sep_units,
    'nbins': nbins,
    'var_method':'jackknife',
}

rho_stats_handler = RhoStat(
    output='.',
    treecorr_config=TreeCorrConfig_xi,
    verbose=True
)

tau_stats_handler = TauStat(
    catalogs=rho_stats_handler.catalogs,
    output='.',
    treecorr_config=TreeCorrConfig_xi,
    verbose=True
)

psf_fitter =PSFErrorFit(rho_stats_handler, tau_stats_handler, data_path)

samples = {}
for ver in versions:
    psf_fitter.load_rho_stat(f"rho_stats_{ver}.fits")
    psf_fitter.load_tau_stat(f"tau_stats_{ver}.fits")
    psf_fitter.load_covariance(f"cov_tau_{ver}.npy", cov_type="tau")
    psf_fitter.load_covariance(f"cov_rho_{ver}.npy", cov_type="rho")

    _samples, _, _ = psf_fitter.get_least_squares_params_samples(
        npatch=80,
        apply_debias=False
    )

    samples[ver] = _samples

# %%
# Plot the parameter constraints
g = plots.get_subplot_plotter()

mcsamples = {}
legend_labels = {}
contour_colours = {}
line_args = {}

for i, ver in enumerate(versions):
    mcsamples[ver] = MCSamples(
        samples=samples[ver],
        names=['alpha', 'beta', 'eta'],
        labels=[r'\alpha', r'\beta', r'\eta'],
        label=''
    )

    legend_labels[ver] = dict_label[ver]
    line_args[ver] = {
        'color': f'C{i}'
    }
    contour_colours[ver] = f'C{i}'

g.triangle_plot(
    list(mcsamples.values()),
    filled=True,
    contour_colors=list(contour_colours.values()),
    line_args=list(line_args.values()),
    legend_labels=list(legend_labels.values())
)

g.export("figures/chap4/xi_sys_params_triangle_plot.pdf")
plt.show()

# %%
#Estimate xi_sys for each version
xi_sys = {}
for ver in versions:
    _samples = samples[ver]

    # load the rho and tau stats in PSFErrorFit object
    psf_fitter.load_rho_stat(f"rho_stats_{ver}.fits")
    psf_fitter.load_tau_stat(f"tau_stats_{ver}.fits")

    nbins = psf_fitter.rho_stat_handler._treecorr_config['nbins']
    xi_psf_sys_samples = np.array([]).reshape(0, nbins)
    for i in range(len(_samples)):
        xi_psf_sys = psf_fitter.compute_xi_psf_sys(_samples[i])
        xi_psf_sys_samples = np.vstack((xi_psf_sys_samples, xi_psf_sys))

    theta = psf_fitter.rho_stat_handler.rho_stats['theta']
    xi_psf_sys_quant = np.quantile(
        xi_psf_sys_samples, [0.16, 0.5, 0.84], axis=0
    )

    xi_sys[ver] = {
        'theta': theta,
        'xi_sys_quant': xi_psf_sys_quant
    }

# %%
# Load the measured xi and their covariances
gg_145 = treecorr.GGCorrelation(**TreeCorrConfig_xi)
gg_1463 = treecorr.GGCorrelation(**TreeCorrConfig_xi)
gg_148 = treecorr.GGCorrelation(**TreeCorrConfig_xi)

gg_145.read(
    f"{data_path}/SP_v1.4.5_leak_corr_xi_minsep=1.0_maxsep=250.0_nbins=20_npatch=1.txt"
)
gg_1463.read(
    f"{data_path}/SP_v1.4.6.3_leak_corr_xi_minsep=1.0_maxsep=250.0_nbins=20_npatch=1.txt"
)
gg_148.read(
    f"{data_path}/SP_v1.4.8_leak_corr_xi_minsep=1.0_maxsep=250.0_nbins=20_npatch=1.txt"
)

# %%
# Load the covariance matrices
cov_145 = np.loadtxt(
    f"{data_path}/covariance_SP_v1.4.5_leak_corr_A_ng_minsep=1.0_maxsep=250.0_nbins=20_masked_processed.txt"
)
cov_1463 = np.loadtxt(
    f"{data_path}/covariance_SP_v1.4.6.3_leak_corr_A_ng_minsep=1.0_maxsep=250.0_nbins=20_masked_processed.txt"
)
cov_148 = np.loadtxt(
    f"{data_path}/covariance_SP_v1.4.8_leak_corr_A_ng_minsep=1.0_maxsep=250.0_nbins=20_masked_processed.txt"
)

# %%
# Check a plot of the correlation functions
plt.figure()

plt.errorbar(
    gg_145.meanr, gg_145.xip, yerr=np.sqrt(cov_145.diagonal())[:20], fmt='o', label='SP_v1.4.5_leak_corr'
)
plt.errorbar(
    gg_1463.meanr, gg_1463.xip, yerr=np.sqrt(cov_1463.diagonal())[:20], fmt='o', label='SP_v1.4.6.3_leak_corr'
)
plt.errorbar(
    gg_148.meanr, gg_148.xip, yerr=np.sqrt(cov_148.diagonal())[:20], fmt='o', label='SP_v1.4.8_leak_corr'
)

plt.xscale('log')
plt.yscale('log')
plt.xlabel(r'$\theta$ [arcmin]')
plt.ylabel(r'$\xi_+$')
plt.legend()
plt.show()

# %%
# Plot the ratio w.r.t the correlation function (xi_sys/xip)
treecorr_GGcorrelator = {
    "SP_v1.4.5_leak_corr": gg_145,
    "SP_v1.4.6.3_leak_corr": gg_1463,
    "SP_v1.4.8_leak_corr": gg_148
}

plt.figure()

offset = 0.05
for idx, ver in enumerate(versions):
    _gg = treecorr_GGcorrelator[ver]
    _xi_sys_quant = xi_sys[ver]['xi_sys_quant']

    ratio_mean = _xi_sys_quant[1] / _gg.xip
    theta = _gg.meanr
    jittered_theta = theta * (1 + offset * idx)
    plt.errorbar(
        jittered_theta,
        _xi_sys_quant[1] / _gg.xip,
        yerr=[ratio_mean - _xi_sys_quant[0] / _gg.xip, _xi_sys_quant[2] / _gg.xip - ratio_mean],
        fmt='o',
        label=dict_label[ver],
        capsize=2
    )

threshold = 0.10

plt.axhspan(
    -threshold,
    threshold,
    color='black',
    alpha=0.1,
    label=r"$10\%$ threshold"
)
plt.axhline(
    threshold,
    color='black',
    ls='--'
)
plt.axhline(
    -threshold,
    color='black',
    ls='--'
)
bottom, top = plt.ylim()
plt.ylim(0.0, top)
plt.xscale('log')
plt.gca().yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
plt.legend()
plt.xlabel(r'$\vartheta$ [arcmin]')
plt.ylabel(r'$[\xi_{\rm sys} / \xi_+](\vartheta)$')

plt.savefig("figures/chap4/xi_sys_ratio_xip.pdf", bbox_inches='tight')
plt.show()

# %%
# Same ratio but w.r.t the error bars (xi_sys/sigma_xip)

cov_versions = {
    "SP_v1.4.5_leak_corr": cov_145,
    "SP_v1.4.6.3_leak_corr": cov_1463,
    "SP_v1.4.8_leak_corr": cov_148
}

plt.figure()

for idx, ver in enumerate(versions):
    _gg = treecorr_GGcorrelator[ver]
    _xi_sys_quant = xi_sys[ver]['xi_sys_quant']
    _cov = cov_versions[ver]

    ratio_mean = _xi_sys_quant[1] / np.sqrt(_cov.diagonal())[:20]
    theta = _gg.meanr
    jittered_theta = theta * (1 + offset * idx)
    plt.errorbar(
        jittered_theta,
        ratio_mean,
        yerr=[ratio_mean - _xi_sys_quant[0] / np.sqrt(_cov.diagonal())[:20], _xi_sys_quant[2] / np.sqrt(_cov.diagonal())[:20] - ratio_mean],
        fmt='o',
        label=dict_label[ver],
        capsize=2
    )

threshold = 0.50
plt.axhspan(
    -threshold,
    threshold,
    color='black',
    alpha=0.1,
    label=fr"${threshold*100}\%$ threshold"
)
plt.axhline(
    threshold,
    color='black',
    ls='--'
)
plt.axhline(
    -threshold,
    color='black',
    ls='--'
)
bottom, top = plt.ylim()
plt.ylim(0.0, top)

plt.xlabel(r'$\vartheta$ [arcmin]')
plt.ylabel(r'$[\xi_{\rm sys} / \sigma_{\xi_+}](\vartheta)$')
plt.xscale('log')
plt.gca().yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
plt.legend()

plt.savefig("figures/chap4/xi_sys_ratio_error_bars.pdf", bbox_inches='tight')
plt.show()
# %%
