"""
This script computes B mode estimator for different experiments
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
import treecorr
import healpy as hp
from astropy.io import fits
import pymaster as nmt
import namaster_utils as nmtu
import yaml
from sp_validation.b_modes import calculate_pure_eb_correlation, calculate_cosebis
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

    snakemake = snakemake_interactive("B_mode_estimation", workdir="../")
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
# List of experiments to process
experiments = [
    "GLASS_mock",
    "DESY3",
    "KiDS-1000",
    "HSCY3"
]

# Load the configuration file for the weak lensing experiment
path_config = config["config_wl_experiment"]

with open(path_config, "r") as f:
    config_wl_experiment = yaml.safe_load(f)


# %%
def return_calibrated_cols(experiment, config):
    """
    Returns the calibrated columns for a given experiment based on the configuration
    """
    if experiment not in experiments:
        raise ValueError(f"Experiment {experiment} not found in configuration")
    
    # Load the galaxy catalog
    catalog = fits.getdata(
        os.path.join(
            config_wl_experiment["dataset_directory"],
            config_wl_experiment[experiment]["subdir"],
            config_wl_experiment[experiment]["path"]
        )
    )

    # Get the ra, dec, and uncalibrated columns
    ra = catalog[config_wl_experiment[experiment]["ra_col"]]
    dec = catalog[config_wl_experiment[experiment]["dec_col"]]
    e1 = catalog[config_wl_experiment[experiment]["e1_col"]]
    e2 = catalog[config_wl_experiment[experiment]["e2_col"]]
    w = catalog[config_wl_experiment[experiment]["w_col"]]

    # Apply calibration if needed
    if experiment == "KiDS-1000":
        e1 -= np.average(e1, weights=w)
        e2 -= np.average(e2, weights=w)
    elif experiment == "DESY3":
        R11 = catalog[config_wl_experiment[experiment]["R11_col"]]
        R22 = catalog[config_wl_experiment[experiment]["R22_col"]]
        e1 -= np.average(e1, weights=w)
        e1 /= np.average(R11, weights=w)
        e2 -= np.average(e2, weights=w)
        e2 /= np.average(R22, weights=w)
    elif experiment == "HSCY3":
        m = catalog[config_wl_experiment[experiment]["m_col"]]
        c1 = catalog[config_wl_experiment[experiment]["c1_col"]]
        c2 = catalog[config_wl_experiment[experiment]["c2_col"]]
        e_rms = catalog[config_wl_experiment[experiment]["e_rms_col"]]
        mask = (catalog[config_wl_experiment[experiment]["flag_col"]] == 1)

        # Mask B-mode region
        logging.info(f"Masking {np.sum(~mask)} galaxies for HSC Y3 based on B-mode flag column")
        ra, dec, e1, e2, w = ra[mask], dec[mask], e1[mask], e2[mask], w[mask]
        m, c1, c2, e_rms = m[mask], c1[mask], c2[mask], e_rms[mask]

        # Compute the shear responsivity
        r = 1 - np.average(e_rms**2, weights=w)
        mhat = np.average(m, weights=w)

        # Calibrate the ellipticities
        e1 = (2*r*(1+mhat))**(-1)*e1 - c1 / (1+mhat)
        e2 = (2*r*(1+mhat))**(-1)*e2 - c2 / (1+mhat)

        e1 -= np.average(e1, weights=w)
        e2 -= np.average(e2, weights=w)
    elif experiment == "GLASS_mock":
        ra[ra<0] += 360 #Make sure the ra is between 0 and 360
    return ra, dec, e1, e2, w

# %%
def get_power_spectra(ra, dec, e1, e2, w, b_lmax, b):
    """
    Computes the power spectra using Namaster
    """
    # Compute Cls from catalog-based method
    field_a_cat, field_b_cat, wsp_cat = nmtu.get_field_and_workspace_from_catalog(
        b_lmax, b, ra, dec, e1, e2, w
    )
    _, cl_cat_based_decoupled = nmtu.compute_cl_from_field_and_workspace(
        field_a_cat, field_a_cat, wsp_cat, b
    )

    return cl_cat_based_decoupled

def get_covariance(ra, dec, e1, e2, w, b_lmax, b, nside, cl_decoupled):
    """
    Computes the covariance matrix using NaMaster
    """
    # Get the n_gal map
    n_gal_map = nmtu.get_n_gal_map(ra, dec, w, nside)

    # Get the field and workspace for the covariance
    field_a_cov, _, wsp_cov = nmtu.get_field_and_workspace_from_map(
        b_lmax, b, n_gal_map
    )

    # Compute the noise bias
    variance_map = nmtu.get_variance_map(nside, ra, dec, e1, e2, w)
    noise_bias = hp.nside2pixarea(nside)*np.mean(variance_map)

    noise_bias_cl = np.zeros((4, lmax))
    noise_bias_cl[0, :] = noise_bias
    noise_bias_cl[3, :] = noise_bias

    noise_bias_cl = wsp_cov.decouple_cell(noise_bias_cl) #Decouple
    noise_bias_cl = b.unbin_cell(noise_bias_cl) #Unbin
    lowest_ell = b.get_ell_list(0)[0]
    for i in range(4):
        noise_bias_cl[i, :lowest_ell] = noise_bias_cl[i, lowest_ell] #Fill the data vector below lmin

    fiducial_cl = b.unbin_cell(cl_decoupled) + noise_bias_cl
    coupling_mat = wsp_cov.get_coupling_matrix()
    coupling_mat_re = np.reshape(coupling_mat, (4, lmax, 4, lmax), order='F')
    fiducial_cl = np.tensordot(
        coupling_mat_re, fiducial_cl
    ) / np.mean(n_gal_map**2) #couple and divide by the mean of the mask squared

    # Compute the covariance matrix
    cw = nmt.NmtCovarianceWorkspace.from_fields(field_a_cov, field_a_cov, field_a_cov, field_a_cov)

    n_ell_actual = b.get_n_bands()

    covar_22_22 = nmt.gaussian_covariance(cw, 2, 2, 2, 2,
                                                        fiducial_cl,
                                                        fiducial_cl,
                                                        fiducial_cl,
                                                        fiducial_cl,
                                                        wsp_cov, wb=wsp_cov).reshape([n_ell_actual, 4, n_ell_actual, 4])
    
    return covar_22_22

def save_covariance(covar_22_22, out_path):
    covar_EE_EE = covar_22_22[:, 0, :, 0]
    covar_EE_EB = covar_22_22[:, 0, :, 1]
    covar_EE_BE = covar_22_22[:, 0, :, 2]
    covar_EE_BB = covar_22_22[:, 0, :, 3]
    covar_EB_EE = covar_22_22[:, 1, :, 0]
    covar_EB_EB = covar_22_22[:, 1, :, 1]
    covar_EB_BE = covar_22_22[:, 1, :, 2]
    covar_EB_BB = covar_22_22[:, 1, :, 3]
    covar_BE_EE = covar_22_22[:, 2, :, 0]
    covar_BE_EB = covar_22_22[:, 2, :, 1]
    covar_BE_BE = covar_22_22[:, 2, :, 2]
    covar_BE_BB = covar_22_22[:, 2, :, 3]
    covar_BB_EE = covar_22_22[:, 3, :, 0]
    covar_BB_EB = covar_22_22[:, 3, :, 1]
    covar_BB_BE = covar_22_22[:, 3, :, 2]
    covar_BB_BB = covar_22_22[:, 3, :, 3]

    # Saving the covariance matrix
    hdu = fits.HDUList()

    hdu.append(fits.ImageHDU(covar_EE_EE, name="COVAR_EE_EE"))
    hdu.append(fits.ImageHDU(covar_EE_EB, name="COVAR_EE_EB"))
    hdu.append(fits.ImageHDU(covar_EE_BE, name="COVAR_EE_BE"))
    hdu.append(fits.ImageHDU(covar_EE_BB, name="COVAR_EE_BB"))
    hdu.append(fits.ImageHDU(covar_EB_EE, name="COVAR_EB_EE"))
    hdu.append(fits.ImageHDU(covar_EB_EB, name="COVAR_EB_EB"))
    hdu.append(fits.ImageHDU(covar_EB_BE, name="COVAR_EB_BE"))
    hdu.append(fits.ImageHDU(covar_EB_BB, name="COVAR_EB_BB"))
    hdu.append(fits.ImageHDU(covar_BE_EE, name="COVAR_BE_EE"))
    hdu.append(fits.ImageHDU(covar_BE_EB, name="COVAR_BE_EB"))
    hdu.append(fits.ImageHDU(covar_BE_BE, name="COVAR_BE_BE"))
    hdu.append(fits.ImageHDU(covar_BE_BB, name="COVAR_BE_BB"))
    hdu.append(fits.ImageHDU(covar_BB_EE, name="COVAR_BB_EE"))
    hdu.append(fits.ImageHDU(covar_BB_EB, name="COVAR_BB_EB"))
    hdu.append(fits.ImageHDU(covar_BB_BE, name="COVAR_BB_BE"))
    hdu.append(fits.ImageHDU(covar_BB_BB, name="COVAR_BB_BB"))

    hdu.writeto(out_path, overwrite=True)

def measure_correlation_function(ra, dec, e1, e2, w, treecorr_config, n_patch):
    """
    Measures the correlation function using TreeCorr
    """
    cat = treecorr.Catalog(
        ra=ra,
        dec=dec,
        g1=e1, #TreeCorr uses the opposite sign convention for the ellipticities
        g2=e2,
        w=w,
        ra_units="degrees",
        dec_units="degrees",
        npatch=n_patch
    )
    gg = treecorr.GGCorrelation(**treecorr_config)
    gg.process(cat)
    return gg

# %%
# Specify the namaster configuration
nside = 2048
lmin = 8
lmax = 2048
b_lmax = lmax - 1
n_ell_bins = 32

b = nmtu.get_namaster_bin(
    lmin, lmax, b_lmax, n_ell_bins, binning_spacing="power"
)

# Specify the treecorr configuration for the finely binned correlation functions
theta_min = 1.0
theta_max = 250.0
nbins = 20

treecorr_config = {
    "min_sep": theta_min,
    "max_sep": theta_max,
    "sep_units": "arcmin",
    "nbins": nbins,
}

theta_min_fine = 0.1
theta_max_fine = 600
nbins_fine = 2_000
n_patch = 128

treecorr_config_fine = {
    "min_sep": theta_min_fine,
    "max_sep": theta_max_fine,
    "sep_units": "arcmin",
    "nbins": nbins_fine,
}

# %%
# Loop on all experiments and perform the measurements
results = {}
for experiment in experiments:
    logging.info(f"Processing experiment: {experiment}")

    logging.info("Loading calibrated columns")
    ra, dec, e1, e2, w = return_calibrated_cols(experiment, config_wl_experiment)
    print(np.any(np.isnan(e1)), np.any(np.isnan(e2)), np.any(np.isnan(w)))

    logging.info("Measuring angular power spectra")
    # Compute the spectra
    cl_cat_based_decoupled = get_power_spectra(ra, dec, e1, e2, w, b_lmax, b)

    # Save the spectra
    outpath = "data/B_modes/pseudo_cl_" + experiment + ".fits"

    ell_eff = b.get_effective_ells()

    col1 = fits.Column(name="ELL", format="D", array=ell_eff)
    col2 = fits.Column(name="EE", format="D", array=cl_cat_based_decoupled[0])
    col3 = fits.Column(name="EB", format="D", array=cl_cat_based_decoupled[1])
    col4 = fits.Column(name="BB", format="D", array=cl_cat_based_decoupled[3])
    coldefs = fits.ColDefs([col1, col2, col3, col4])
    cell_hdu = fits.BinTableHDU.from_columns(coldefs, name="PSEUDO_CELL")

    cell_hdu.writeto(outpath, overwrite=True)

    # Compute the covariance matrix
    covar_22_22 = get_covariance(ra, dec, e1, e2, w, b_lmax, b, nside, cl_cat_based_decoupled)

    logging.info("Saving results")

    # Saveing the covariance
    outpath_cov = "data/B_modes/pseudo_cl_covariance_" + experiment + ".fits"

    save_covariance(covar_22_22, outpath_cov)

    logging.info("Measuring correlation functions")
    # Compute the coarse correlation function
    gg = measure_correlation_function(ra, dec, e1, e2, w, treecorr_config, n_patch)

    # Compute the finely binned correlation function
    gg_fine = measure_correlation_function(ra, dec, e1, e2, w, treecorr_config_fine, n_patch)

    logging.info("Compute pure EB correlation function")
    pure_EB_results = calculate_pure_eb_correlation(
        gg,
        gg_fine
    )
    pure_EB_results.pop("gg_int")

    logging.info("Saving results")
    pickle.dump(pure_EB_results, open("data/B_modes/pure_EB_correlation_" + experiment + ".pkl", "wb"))

    logging.info("Computing COSEBIs")
    gg_fine.npatch1 = n_patch
    cosebis_results = calculate_cosebis(
        gg_fine,
        nmodes=20,
        scale_cuts=[(0.5, 300)]
    )

    logging.info("Saving results")
    pickle.dump(cosebis_results, open("data/B_modes/cosebis_" + experiment + ".pkl", "wb"))


# %%
