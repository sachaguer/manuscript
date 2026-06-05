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
def get_sel_bias_hsc(weight, magA10, res):
    """This utility gets the selection bias (multiplicative and additive)
    Script from https://github.com/mr-superonion/hsc-y3-calib
    
    Args:
        weight (ndarray):   weight for dataset.  E.g., lensing shape weight,
                            Sigma_c^-2 weight
        magA10 (ndarray):   aperture magnitude (1 arcsec) for dataset
        res (ndarray):      resolution factor for dataset
    Returns:
        m_sel (float):      multiplicative edge-selection bias
        a_sel (float):      additive edge-selection bias (c1)
        m_sel_err (float):  1-sigma uncertainty in m_sel
        a_sel_err (float):  1-sigma uncertainty in a_sel
    """

    if not (np.all(np.isfinite(weight))):
        raise ValueError("Non-finite weight")
    if not (np.all(weight) >= 0.0):
        raise ValueError("Negative weight")
    wSum = np.sum(weight)

    bin_magA = 0.025
    pedgeM = np.sum(weight[(magA10 >= 25.5 - bin_magA)]) / wSum / bin_magA

    bin_res = 0.01
    pedgeR = np.sum(weight[(res <= 0.3 + bin_res)]) / wSum / bin_res

    m_sel = -0.059 * pedgeM + 0.019 * pedgeR
    a_sel = 0.0064 * pedgeM + 0.0063 * pedgeR

    # assume the errors for 2 cuts are independent.
    m_err = np.sqrt((0.0089 * pedgeM) ** 2.0 + (0.0013 * pedgeR) ** 2.0)
    a_err = np.sqrt((0.0034 * pedgeM) ** 2.0 + (0.0009 * pedgeR) ** 2.0)
    return m_sel, a_sel, m_err, a_err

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
        mag = catalog[config_wl_experiment[experiment]["mag_col"]]
        resol = catalog[config_wl_experiment[experiment]["resol_col"]]
        psf_q11 = catalog[config_wl_experiment[experiment]["psf_q11_col"]]
        psf_q22 = catalog[config_wl_experiment[experiment]["psf_q22_col"]]
        psf_q12 = catalog[config_wl_experiment[experiment]["psf_q12_col"]]
        mask = (catalog[config_wl_experiment[experiment]["flag_col"]] == 1)

        # Mask B-mode region
        logging.info(f"Masking {np.sum(~mask)} galaxies for HSC Y3 based on B-mode flag column")
        ra, dec, e1, e2, w = ra[mask], dec[mask], e1[mask], e2[mask], w[mask]
        m, c1, c2, e_rms = m[mask], c1[mask], c2[mask], e_rms[mask]

        # Change polarization convention
        e2 = -e2
        c2 = -c2

        
        # Compute the shear responsivity and the average m bias
        r = 1 - np.average(e_rms**2, weights=w)
        mhat = np.average(m, weights=w)

        # Compute selection biases
        mag = mag[mask]
        resol = resol[mask]
        psf_q11, psf_q22, psf_q12 = psf_q11[mask], psf_q22[mask], psf_q12[mask]
        psf_e1 = (psf_q11 - psf_q22) / (psf_q11 + psf_q22)
        psf_e2 = 2*psf_q12 / (psf_q11 + psf_q22)
        m_sel, a_sel, m_err, a_err = get_sel_bias_hsc(w, mag, resol)

        # Calibrate the ellipticities
        e1 = (e1/(2*r*(1+mhat)) - c1 / (1+mhat) - a_sel * psf_e1) / (1+m_sel)
        e2 = (e2/(2*r*(1+mhat)) - c2 / (1+mhat) - a_sel * psf_e2) / (1+m_sel)
        
     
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

"""
# %%
experiment = "HSCY3"
catalog = fits.getdata(
        os.path.join(
            config_wl_experiment["dataset_directory"],
            config_wl_experiment[experiment]["subdir"],
            config_wl_experiment[experiment]["path"]
        )
    )

# %%
# Get the ra, dec, and uncalibrated columns
ra = catalog[config_wl_experiment[experiment]["ra_col"]]
dec = catalog[config_wl_experiment[experiment]["dec_col"]]
e1 = catalog[config_wl_experiment[experiment]["e1_col"]]
e2 = catalog[config_wl_experiment[experiment]["e2_col"]]
w = catalog[config_wl_experiment[experiment]["w_col"]]

# %%
# Bin the catalog to make a number count healpix map
nside = 2048
n_gal_map = nmtu.get_n_gal_map(ra, dec, w, nside)

hp.mollview(n_gal_map, title="Number of galaxies per pixel", unit="gal/pixel")
plt.show()

# %%
mask_b_modes = catalog[config_wl_experiment[experiment]["flag_col"]] == 1

# %%
# Make a map with the masked galaxies
ra_masked = ra[mask_b_modes]
dec_masked = dec[mask_b_modes]
w_masked = w[mask_b_modes]
e1_masked = e1[mask_b_modes]
e2_masked = e2[mask_b_modes]

n_gal_map_masked = nmtu.get_n_gal_map(ra_masked, dec_masked, w_masked, nside)
hp.mollview(n_gal_map_masked, title="Number of galaxies per pixel (masked)", unit="gal/pixel")
plt.show()

# %%
# Compute cl in the masked and unmasked case

field_a_cat, field_b_cat, wsp_cat = nmtu.get_field_and_workspace_from_catalog(
    b_lmax, b, ra_masked, dec_masked, e1_masked, e2_masked, w_masked, pol_factor=1
)
_, cl_cat_based_decoupled_masked = nmtu.compute_cl_from_field_and_workspace(
    field_a_cat, field_a_cat, wsp_cat, b
)

field_a_cat_full, field_b_cat_full, wsp_cat_full = nmtu.get_field_and_workspace_from_catalog(
    b_lmax, b, ra, dec, e1, e2, w, pol_factor=1
)
_, cl_cat_based_decoupled_full = nmtu.compute_cl_from_field_and_workspace(
    field_a_cat_full, field_a_cat_full, wsp_cat_full, b
)

# %%
# plot
ell_eff = b.get_effective_ells()
plt.figure(figsize=(8, 6))

plt.plot(
    ell_eff,
    ell_eff*cl_cat_based_decoupled_masked[3],
)

plt.plot(
    ell_eff,
    ell_eff*cl_cat_based_decoupled_full[3],
)
plt.plot(
    ell_eff,
    ell_eff*cl_cat_based_decoupled_full[0],
)

plt.xscale('log')

plt.show()

# %%
# Do the calibration
m = catalog[config_wl_experiment[experiment]["m_col"]][mask_b_modes]
c1 = catalog[config_wl_experiment[experiment]["c1_col"]][mask_b_modes]
c2 = catalog[config_wl_experiment[experiment]["c2_col"]][mask_b_modes]
e_rms = catalog[config_wl_experiment[experiment]["e_rms_col"]][mask_b_modes]

# Compute the shear responsivity
r = 1 - np.average(e_rms**2, weights=w_masked)
mhat = np.average(m, weights=w_masked)

# Calibrate the ellipticities
e1_cal = e1_masked/(2*r*(1+mhat)) - c1 / (1+mhat)
e2_cal = e2_masked/(2*r*(1+mhat)) - c2 / (1+mhat)

# %%
# Compute the power spectrum with the calibrated ellipticities
field_a_cat_cal, field_b_cat_cal, wsp_cat_cal = nmtu.get_field_and_workspace_from_catalog(
    b_lmax, b, ra_masked, dec_masked, e1_cal, e2_cal, w_masked, pol_factor=1
)
_, cl_cat_based_decoupled_cal = nmtu.compute_cl_from_field_and_workspace(
    field_a_cat_cal, field_a_cat_cal, wsp_cat_cal, b
)

# %%
# Plot
ell_eff = b.get_effective_ells()
plt.figure(figsize=(8, 6))

plt.plot(
    ell_eff,
    ell_eff*cl_cat_based_decoupled_cal[3], label='Calibrated (masked)'
)

plt.plot(
    ell_eff,
    ell_eff*cl_cat_based_decoupled_full[3], label='Uncalibrated (full)'
)

plt.plot(
    ell_eff,
    ell_eff*cl_cat_based_decoupled_masked[3], label='Uncalibrated (masked)'
)
plt.plot(
    ell_eff,
    ell_eff*cl_cat_based_decoupled_cal[0], label='Calibrated EE (masked)'
)

plt.legend()
plt.xscale('log')
plt.show()

# %%
# Correct for the selection bias
mag10a = catalog["i_apertureflux_10_mag"]
resol = catalog["i_hsmshaperegauss_resolution"]
m_sel, a_sel, m_err, a_err = get_sel_bias_hsc(w, mag10a, resol)
m_sel_masked, a_sel_masked, m_err_masked, a_err_masked = get_sel_bias_hsc(w_masked, mag10a[mask_b_modes], resol[mask_b_modes])


# %%
# Calibrate the ellipticities in the masked and unmasked case
m = catalog[config_wl_experiment[experiment]["m_col"]]
c1 = catalog[config_wl_experiment[experiment]["c1_col"]]
c2 = catalog[config_wl_experiment[experiment]["c2_col"]]
e_rms = catalog[config_wl_experiment[experiment]["e_rms_col"]]

r = 1 - np.average(e_rms**2, weights=w)
mhat = np.average(m, weights=w)

psf_q11 = catalog["i_sdssshape_psf_shape11"]
psf_q22 = catalog["i_sdssshape_psf_shape22"]
psf_q12 = catalog["i_sdssshape_psf_shape12"]

psf_e1 = (psf_q11 - psf_q22) / (psf_q11 + psf_q22)
psf_e2 = 2*psf_q12 / (psf_q11 + psf_q22)

e1_cal_full = (e1/(2*r*(1+mhat)) - c1 / (1+mhat) - a_sel * psf_e1) / (1+m_sel)
e2_cal_full = (e2/(2*r*(1+mhat)) - c2 / (1+mhat) - a_sel * psf_e2) / (1+m_sel)

e1_cal_full -= np.average(e1_cal_full, weights=w)
e2_cal_full -= np.average(e2_cal_full, weights=w)

r_masked = 1 - np.average(e_rms[mask_b_modes]**2, weights=w_masked)
mhat_masked = np.average(m[mask_b_modes], weights=w_masked)

e1_cal_masked = (e1_masked/(2*r_masked*(1+mhat_masked)) - c1[mask_b_modes] / (1+mhat_masked) - a_sel_masked * psf_e1[mask_b_modes]) / (1+m_sel_masked)
e2_cal_masked = (e2_masked/(2*r_masked*(1+mhat_masked)) - c2[mask_b_modes] / (1+mhat_masked) - a_sel_masked * psf_e2[mask_b_modes]) / (1+m_sel_masked)

e1_cal_masked -= np.average(e1_cal_masked, weights=w_masked)
e2_cal_masked -= np.average(e2_cal_masked, weights=w_masked)

# %%
# Compute the power spectrum with the calibrated ellipticities and selection bias correction
# Do it for masked and unmasked
field_a_cat_cal, field_b_cat_cal, wsp_cat_cal = nmtu.get_field_and_workspace_from_catalog(
    b_lmax, b, ra, dec, e1_cal_full, e2_cal_full, w, pol_factor=1
)
_, cl_cat_based_decoupled_cal_full = nmtu.compute_cl_from_field_and_workspace(
    field_a_cat_cal, field_a_cat_cal, wsp_cat_cal, b
)

field_a_cat_cal_sel, field_b_cat_cal_sel, wsp_cat_cal_sel = nmtu.get_field_and_workspace_from_catalog(
    b_lmax, b, ra_masked, dec_masked, e1_cal_masked, e2_cal_masked, w_masked, pol_factor=1
)
_, cl_cat_based_decoupled_cal_sel = nmtu.compute_cl_from_field_and_workspace(
    field_a_cat_cal_sel, field_a_cat_cal_sel, wsp_cat_cal_sel, b
)

# %%
# Plot

plt.figure(figsize=(8, 6))

plt.plot(
    ell_eff,
    ell_eff*cl_cat_based_decoupled_cal_sel[3],
    label="Calibrated + selection bias correction (masked)"
)
plt.plot(
    ell_eff,
    ell_eff*cl_cat_based_decoupled_cal_full[3],
    label="Calibrated + selection bias correction (full)"
)

plt.plot(
    ell_eff,
    ell_eff*cl_cat_based_decoupled_cal[3],
    label="Calibrated (masked)"
)

plt.xscale("log")
plt.xlabel(r"$\ell$")
plt.ylabel(r"$\ell C_\ell^{BB}$")
plt.ylim(-0.6e-7, 0.6e-7)
plt.legend()

plt.show()

# %%
# Try to do a calibration per tomo-bin
tomo_bin_id = catalog['hsc_y3_zbin']

# %%
ra_des, dec_des, e1_des, e2_des, w_des = return_calibrated_cols("HSCY3", config_wl_experiment)


# %%
# Compute the spectra for DESY3
cl_cat_based_decoupled_des = get_power_spectra(ra_des, dec_des, e1_des, e2_des, w_des, b_lmax, b)

# %%
# Plot EE and BB on the same plot
ell_eff = b.get_effective_ells()
plt.figure(figsize=(8, 6))

plt.plot(
    ell_eff,
    ell_eff*cl_cat_based_decoupled_des[0],
    label="EE"
)
plt.plot(
    ell_eff,
    ell_eff*cl_cat_based_decoupled_des[3],
    label="BB"
)

plt.xscale("log")
plt.xlabel(r"$\ell$")
plt.ylabel(r"$\ell C_\ell$")
plt.legend()
plt.show()
# %%
"""