"""
Script to perform the validation of the UNIONS forward model based on the GowerStreet simulations.
A specific focus is given to intrinsic alignment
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
import yaml
import ctypes
from astropy.io import fits
from tqdm import tqdm
import healpy as hp
import glass.shells
import configparser
import subprocess

# Import utils toolbox
import utils as phd_utils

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

    snakemake = snakemake_interactive("unions_forward_model_ia_validation", workdir="../")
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
# Import 
from UNIONS_fm.forward_model import forward, weight_map_w_redshift
from UNIONS_fm.ray_trace import ray_trace, intrinsic_alignments

# %%
config_forward_model_path = config.get("config_unions_fm")
with open(config_forward_model_path, "r") as f:
    config_forward_model = yaml.safe_load(f)

# %%
# Perform the forward model
path_sims = config_forward_model['simulation']['path_simulation']
path_info = config_forward_model['simulation']['path_info']
sim_idx = config_forward_model['simulation']['sim_number']
sim_name = config_forward_model['simulation']['sim_name']
ray_tracing_method = config_forward_model['ray_tracing']['method']
nside = config_forward_model['preprocessing']['nside']
nside_intermediate = config_forward_model['preprocessing'].get('nside_intermediate', None)

verbose = True if config_forward_model['verbose'] == 'T' else False

kappa_lensing, gamma_lensing, overdensity_array, z_bin_edges, cosmo_params = forward(
        path_sims, path_info, sim_name=sim_name, sim_number=sim_idx, nside=nside, nside_intermediate=nside_intermediate, method=ray_tracing_method, verbose=verbose
)
# %%
# Project the convergence and shear maps
dndz_path = config_forward_model['redshift_distribution']['path_dndz']
redshift_distr = np.loadtxt(dndz_path)

kappa_bar, _ = weight_map_w_redshift(kappa_lensing, z_bin_edges, (redshift_distr[:, 1], redshift_distr[:, 0]))
gamma_bar, _ = weight_map_w_redshift(gamma_lensing, z_bin_edges, (redshift_distr[:, 1], redshift_distr[:, 0]))

# %%
A_ia = 0.49
eta_ia = 0.

kappa_ia = intrinsic_alignments(overdensity_array, z_bin_edges, cosmo_params, A_ia=A_ia, eta_ia=eta_ia)

# %%
# Load the redshift distribution
dndz_path = config_forward_model['redshift_distribution']['path_dndz']
redshift_distr = np.loadtxt(dndz_path)
z, dndz = redshift_distr[:, 0], redshift_distr[:, 1]

# %%
kappa_ia_bar = np.zeros_like(kappa_lensing[0])

weights = glass.shells.tophat_windows(z_bin_edges)

for i in range(len(z_bin_edges)-1):
    z_i, dndz_i = glass.shells.restrict(z, dndz, weights[i])

    ngal = np.trapezoid(dndz_i, z_i)
    kappa_ia_bar += ngal * kappa_ia[i]

kappa_ia_bar /= np.trapezoid(dndz, z)

# %%
hp.mollview(kappa_ia_bar, title=r'$\kappa_{\mathrm{IA}}$ ($\delta$NLA)', cmap='inferno')

plt.savefig("figures/chap6/kappa_ia_bar.pdf")
plt.show()

# %%
# Run a theory prediction with cosmosis

# First update the value file
path_value_file = config.get("config_unions_fm_cosmosis_values", None)
path_pipeline_file = config.get("config_unions_fm_cosmosis_pipeline", None)

inputs = {
    "omch2": cosmo_params["Omega_m"]*cosmo_params["h"]**2,
    "ombh2": cosmo_params["Omega_b"]*cosmo_params["h"]**2,
    "h0": cosmo_params["h"],
    "n_s": cosmo_params["n_s"],
    "tau": 0.054,
    "s_8_input": cosmo_params["sigma_8"]*np.sqrt(cosmo_params["Omega_m"]/0.3),
    "w": cosmo_params["w"]
}

config_cosmosis = configparser.ConfigParser()
config_cosmosis.optionxform = str
config_cosmosis.read(path_value_file)


for key, value in inputs.items():
    config_cosmosis["cosmological_parameters"][key] = str(value)

with open(path_value_file, "w") as f:
    config_cosmosis.write(f)

# %%
# Run the pipeline
env = os.environ.copy()
env["LD_LIBRARY_PATH"] = "/home/guerrini/.conda/envs/sp_validation_3.11/lib/python3.11/site-packages/cosmosis/datablock:" + env.get("LD_LIBRARY_PATH", "")
result = subprocess.run(
    ['cosmosis', path_pipeline_file],
    env=env,
    capture_output=True,
    text=True
)

print(result.stdout)
print(result.stderr)

# %%
# Compute the power spectrum of the ia map
nside = 512
lmax = 2*nside
sim_ii_cls = hp.anafast(kappa_ia_bar, pol=True, lmax=lmax, use_pixel_weights=True)

# Read the path where the tau = 0.054power spectrum is saved
pipeline_cosmosis = configparser.ConfigParser()
pipeline_cosmosis.optionxform = str
pipeline_cosmosis.read(path_pipeline_file)

path_output = pipeline_cosmosis["test"]["save_dir"]

ell_theory = np.loadtxt(path_output+"/shear_cl_ii/ell.txt")
theory_ii_cls = np.loadtxt(path_output+"/shear_cl_ii/bin_1_1.txt")

# %%
# Plot the figure
plt.figure()

plt.plot(np.arange(lmax+1), sim_ii_cls)
plt.plot(ell_theory, theory_ii_cls)

plt.xlim(10, 1000)
plt.xscale('log')
plt.yscale('log')

plt.show()
# %%
