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
theta_min = 0.1
theta_max = 250
nbins = 20


TreeCorrConfig_xi = {
    'ra_units': coord_units,
    'dec_units': coord_units,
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
