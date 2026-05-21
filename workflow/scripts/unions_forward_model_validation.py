"""
Script to perform the validation of the UNIONS forward model based on the GowerStreet simulations.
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

    snakemake = snakemake_interactive("unions_forward_model_validation", workdir="../")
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
# Add the unions forward model repo to the sys path
computing_center = config.get("computing_center", None)
if computing_center not in ['candide']:
    raise ValueError("This rule must be run on candide")
else:
    sys.path.insert(0, config["path_unions_forward_model"][computing_center])

# %%
# Import 
from UNIONS_fm.forward_model import forward, weight_map_w_redshift

# %%
# Compile CosMomentum for validation of the convergence maps
os.system("cd ~/CosMomentum/cpp_code; make DSS")
lib = ctypes.CDLL("/home/guerrini/CosMomentum/cpp_code/DSS.so")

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
# Plot maps
nrows, ncols = 1, 3

fig = plt.figure(figsize=(ncols*5, nrows*4))

hp.mollview(
    kappa_bar,
    title="Convergence $\kappa$",
    cmap='inferno',
    sub=(1, 3, 1),
    fig=fig.number
)

hp.mollview(
    gamma_bar.real,
    title="Shear $\gamma_1$",
    cmap='seismic',
    sub=(1, 3, 2),
    fig=fig.number
)

hp.mollview(
    gamma_bar.imag,
    title="Shear $\gamma_2$",
    cmap='seismic',
    sub=(1, 3, 3),
    fig=fig.number
)

fig.tight_layout()

plt.savefig("figures/chap6/shear_map_full_sky_e1.pdf")
plt.show()

# %%
# Define function for smoothing
def get_beam(theta, lmax):
    def top_hat(b, radius):
        return np.where(abs(b) <= radius, 1 / (np.cos(radius) - 1) / (-2 * np.pi), 0)
    t = theta * np.pi / (60 * 180)
    b = np.linspace(0.0, t * 1.2, 10000)
    bw = top_hat(b, t)
    ### plotting the filter
    # plt.plot(b, bw)
    beam = hp.sphtfunc.beam2bl(bw, b, lmax)
    return beam
def smooth_map(args):
    theta, lmax, kappa, nside = args
    beam = get_beam(theta, lmax)
    almkappa = hp.sphtfunc.map2alm(kappa)
    kappa_smooth = hp.sphtfunc.alm2map(hp.sphtfunc.almxfl(almkappa, beam), nside)
    return kappa_smooth

# %%
# Generate theory prediction for the pdf with CosMomentum
#initialising a new universe and its matter content
a_initial = 0.000025
a_final = 1.0

initialise_new_Universe = lib.initialise_new_Universe
initialise_new_Universe.argtypes = [ ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double]
initialise_new_Universe.restype = None

Omfid = cosmo_params['Omega_m']
Obfid = cosmo_params['Omega_b']
hfid = cosmo_params['h']
nsfid = cosmo_params['n_s']
sig8fid = cosmo_params['sigma_8']
wfid = cosmo_params['w']



z = 1.0

initialise_new_Universe(a_initial, a_final, Omfid, Obfid, 0.0, 1.0-Omfid, sig8fid, nsfid, hfid, wfid, 0.0)

# %%
return_Ndelta = lib.return_Ndelta
return_Ndelta.argtypes = []
return_Ndelta.restype = ctypes.c_int
N_delta = return_Ndelta()
return_Ndelta.restype = ctypes.c_int
N_delta = return_Ndelta()

return_convergence_PDF_from_single_z = lib.return_convergence_PDF_from_single_z
# return_convergence_PDF_from_single_z          (                   double* kappa_values,                                      double* PDF,        double z, double theta_in_arcmin,     double f_NL, double var_NL_rescale, int index_of_universe)
return_convergence_PDF_from_single_z.argtypes = [ctypes.POINTER(ctypes.c_double*N_delta),          ctypes.POINTER(ctypes.c_double*N_delta), ctypes.c_double,        ctypes.c_double, ctypes.c_double,       ctypes.c_double,          ctypes.c_int]
return_convergence_PDF_from_single_z.restype = None

return_convergence_PDF_from_source_sample = lib.return_convergence_PDF_from_source_sample
# return_convergence_PDF_from_source_sample          (                   double* kappa_values,                                      double* PDF, double theta_in_arcmin,     double f_NL, double var_NL_rescale, int index_of_galaxy_sample)
return_convergence_PDF_from_source_sample.argtypes = [ctypes.POINTER(ctypes.c_double*N_delta),          ctypes.POINTER(ctypes.c_double*N_delta),        ctypes.c_double, ctypes.c_double,       ctypes.c_double,               ctypes.c_int]
return_convergence_PDF_from_source_sample.restype = None

## This function returns the probability distribution function (PDF) of the cosmic shear convergence
# - from sources at redshift z
# - top-hat smoothing radius theta [arcmin]
# - with primordial bispectrum amplitute f_NL
# - non-linear variance being var_NL_rescale*halofit (Takahashi et al. 2012, Smith et al. 2003)
# - for universe index_of_universe (= 0 if you have only created one universe
def convergence_PDF_at_single_z(z, theta, f_NL, var_NL_rescale, index_of_universe):
    kappa_values     = (ctypes.c_double*N_delta)()
    PDF_values       = (ctypes.c_double*N_delta)()
    return_convergence_PDF_from_single_z(ctypes.byref(kappa_values), ctypes.byref(PDF_values), z, theta, f_NL, var_NL_rescale, index_of_universe)
    return np.array(kappa_values), np.array(PDF_values)


## This function returns the probability distribution function (PDF) of the cosmic shear convergence
# - for galaxy sample index_of_galaxy_sample (= 0 if you have only created one galaxy sample)
# - top-hat smoothing radius theta [arcmin]
# - with primordial bispectrum amplitute f_NL
# - non-linear variance being var_NL_rescale*halofit (Takahashi et al. 2012, Smith et al. 2003)
def convergence_PDF_from_source_sample(theta, f_NL, var_NL_rescale, index_of_galaxy_sample):
    kappa_values     = (ctypes.c_double*N_delta)()
    PDF_values       = (ctypes.c_double*N_delta)()
    return_convergence_PDF_from_source_sample(ctypes.byref(kappa_values), ctypes.byref(PDF_values), theta, f_NL, var_NL_rescale, index_of_galaxy_sample)
    return np.array(kappa_values), np.array(PDF_values)

# %%
add_projected_galaxy_sample = lib.add_projected_galaxy_sample
# add_projected_galaxy_sample          (int index_of_universe, const char *n_of_z_file, double density_in_1_over_arcminSq,        double b1,        double b2,       double a0,       double a1, int bias_model)
add_projected_galaxy_sample.argtypes = [         ctypes.c_int,         ctypes.c_char_p,                    ctypes.c_double,  ctypes.c_double,  ctypes.c_double, ctypes.c_double, ctypes.c_double,   ctypes.c_int]
add_projected_galaxy_sample.restype = None


# %%
# Creating projected galaxy sample
bias_model = 0
density_sample_1 = 0.
b1_sample_1 = 1.6
b2_sample_1 = 0.0
a0 = 1.26
a1 = 0.28
n_of_z_file_str = dndz_path
n_of_z_file = ctypes.c_char_p(n_of_z_file_str.encode('utf-8'))
add_projected_galaxy_sample(0, n_of_z_file, density_sample_1, b1_sample_1, b2_sample_1, a0, a1, bias_model)

# %%
# Compute the theory prediction of the PDF
z = 1.0
theta = 20.0
f_NL = 0.0

var_NL_rescale = 1.0
index_of_universe = 0

index_of_galaxy_sample = 0
theta = 20
kappa_values_from_sample_0, PDF_values_from_sample_0 = convergence_PDF_from_source_sample(theta, f_NL, var_NL_rescale, index_of_galaxy_sample)

# %%
# Get the binning for the map
step = kappa_values_from_sample_0[1] - kappa_values_from_sample_0[0]
start = kappa_values_from_sample_0[0] - step/2
end = kappa_values_from_sample_0[-1] + step/2

bin_edges = np.linspace(start, end, len(kappa_values_from_sample_0)+1)

# %%
# Smooth kappa and get the histogram
nside = 512
lmax = 2*nside
kappa_smooth_bar = smooth_map((theta, lmax, kappa_bar, nside))
hist_kappa_bar, bins_kappa_bar = np.histogram(
    kappa_smooth_bar - np.mean(kappa_smooth_bar), bins=bin_edges, density=True
)

# %%
plt.figure()

plt.plot(bins_kappa_bar[:-1]/np.std(kappa_smooth_bar), hist_kappa_bar, label='Simulations')
plt.plot(kappa_values_from_sample_0/np.std(kappa_smooth_bar), PDF_values_from_sample_0, label='Theory', ls='--', c='C3')

plt.axvline(-1, color='k', linestyle='--')
plt.axvline(1, color='k', linestyle='--')

plt.xlabel(r'SNR')
plt.ylabel(r'$\kappa$ PDF')
plt.yscale('log')

plt.title(fr'$\theta_{{\rm smooth}}={theta}$ arcmin')

plt.legend()

plt.savefig("figures/chap6/kappa_pdf_comparison.pdf")
plt.show()

# %%
# Plot the residuals
residuals = (PDF_values_from_sample_0 - hist_kappa_bar)/PDF_values_from_sample_0

plt.figure()

plt.plot(kappa_values_from_sample_0/np.std(kappa_smooth_bar), residuals)
plt.axhline(0, color='C3', linestyle='--')

plt.axhline(0.1, color='k', linestyle='--')
plt.axhline(-0.1, color='k', linestyle='--')
plt.axhspan(0.1, -0.1, color='k', alpha=0.1, label=r"10\% threshold")

plt.xlabel(r'SNR')
plt.ylabel('$\kappa$ PDF residuals')

plt.xlim(-3, 4)
plt.ylim(-1, 1)

plt.title(rf'$\theta_{{\rm smooth}}={theta}$ arcmin')

plt.legend()


plt.show()

# %%
# Do the same residual plot but iterate on smoothing scales
theta_list = [6, 12, 20]

plt.figure()

for theta in theta_list:
    kappa_values_from_sample_0, PDF_values_from_sample_0 = convergence_PDF_from_source_sample(theta, f_NL, var_NL_rescale, index_of_galaxy_sample)

    # Get the binning for the map
    step = kappa_values_from_sample_0[1] - kappa_values_from_sample_0[0]
    start = kappa_values_from_sample_0[0] - step/2
    end = kappa_values_from_sample_0[-1] + step/2

    bin_edges = np.linspace(start, end, len(kappa_values_from_sample_0)+1)

    kappa_smooth_bar = smooth_map((theta, lmax, kappa_bar, nside))
    hist_kappa_bar, bins_kappa_bar = np.histogram(
        kappa_smooth_bar - np.mean(kappa_smooth_bar), bins=bin_edges, density=True
    )

    residuals = (PDF_values_from_sample_0 - hist_kappa_bar)/PDF_values_from_sample_0

    plt.plot(kappa_values_from_sample_0/np.std(kappa_smooth_bar), residuals, label=rf'$\theta_{{\rm smooth}}={theta}$ arcmin')
plt.axhline(0, color='C3', linestyle='--')

plt.axhline(0.1, color='k', linestyle='--')
plt.axhline(-0.1, color='k', linestyle='--')
plt.axhspan(0.1, -0.1, color='k', alpha=0.1, label=r"10\% threshold")

plt.xlabel(r'SNR')
plt.ylabel('$\kappa$ PDF residuals')

plt.xlim(-3, 4)
plt.ylim(-1, 1)

plt.legend()

plt.savefig("figures/chap6/kappa_pdf_residuals.pdf")
plt.show()

# %%
