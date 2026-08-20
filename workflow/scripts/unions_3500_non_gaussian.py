"""
Docstring TBD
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
import scipy.stats as stats
import scipy.special as sc
from astropy.io import fits
from tqdm import tqdm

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

    snakemake = snakemake_interactive('unions_3500_non_gaussian', workdir="../")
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
#Load data
num_bins = 20
num_bins_cl = 32
xi_pm = np.empty((0, 2*num_bins))
cls_ee = np.empty((0, num_bins_cl))


path = '/n09data/guerrini/glass_mock_v1.4.6.3_v2/results/'
for i in tqdm(range(350)):
    i_str = str(i+1).zfill(5)
    xi_pm_ = fits.getdata(path+f'/xi_glass_mock_{i_str}_4096_nbins={num_bins}.fits')
    if i==0:
        bins = xi_pm_['meanr']
    xi_pm_ = np.array([xi_pm_['xip'], xi_pm_['xim']]).flatten()
    xi_pm = np.vstack([xi_pm, xi_pm_])

    cls_ee_ = np.load(f"{path}/cl_glass_mock_{i_str}_4096.npy")
    if i == 0:
        bins_cl = cls_ee_[0]
    cls_ee_ = cls_ee_[1]
    cls_ee = np.vstack([cls_ee, cls_ee_])

dv_config_space = fits.open(
    "/home/guerrini/sp_validation/cosmo_inference/data/SP_v1.4.6.3_config/SP_v1.4.6.3_B/cosmosis_SP_v1.4.6.3_leak_corr_B_masked.fits"
)
cov_xi_pm = dv_config_space["COVMAT"].data
cov_xi_pm = cov_xi_pm[:2*num_bins, :2*num_bins]

dv_harmonic_space = fits.open(
    "/home/guerrini/sp_validation/cosmo_inference/data/SP_v1.4.6.3_leak_corr_B/cosmosis_SP_v1.4.6.3_leak_corr_B_cell.fits"
)
cov_cl = dv_harmonic_space["COVMAT"].data

# %%
def mean_substract(data_vector):
    mean_dv = np.mean(data_vector, axis=0)
    return data_vector - mean_dv

def get_cov_submatrix(data_vector, e, f):
    cov_submatrix = np.cov(data_vector[:, (e, f)].T)
    return cov_submatrix    

def whitening_step(data_vector, e, f):
    """
    Whitening step for the data vectors between the e-th and f-th elements of the data vectors by extracting the 2x2 sub-covariance matrix.
    """
    cov_submatrix = get_cov_submatrix(data_vector, e, f)
    eigenvalues, eigenvectors = np.linalg.eig(cov_submatrix)
    whitening_transform = eigenvectors @ np.diag(eigenvalues ** (-0.5)) @ eigenvectors.T
    x_white = whitening_transform @ mean_substract(data_vector)[:, (e, f)].T
    return x_white.T

def sum_matrix(data_vector, bins):
    n_bins = data_vector.shape[1]
    output = np.zeros((n_bins, n_bins))

    data_vector = mean_substract(data_vector)
    for i in range(n_bins):
        for j in range(i+1, n_bins):
            x_white = whitening_step(data_vector, i, j)
            s = np.sum(x_white, axis=1)
            hist_s = np.histogram(s, bins=bins, density=True)
            output[i,j] = np.sum(
                (hist_s[0] - stats.norm.pdf(0.5*(hist_s[1][:-1]+hist_s[1][1:]), loc=0, scale=2))**2
            )/bins
            output[j, i] = output[i,j]
    return output

def prod_matrix(data_vector, bins):
    n_bins = data_vector.shape[1]
    output = np.zeros((n_bins, n_bins))

    data_vector = mean_substract(data_vector)
    for i in range(n_bins):
        for j in range(i+1, n_bins):
            x_white = whitening_step(data_vector, i, j)
            s = np.prod(x_white, axis=1)
            hist_s = np.histogram(s, bins=bins, density=True)
            x_1 = stats.norm.rvs(loc=0, scale=1, size=10000)
            x_2 = stats.norm.rvs(loc=0, scale=1, size=10000)
            hist_true = np.histogram(x_1*x_2, bins=bins, density=True)
            output[i,j] = np.sum(
                (hist_s[0] - hist_true[0])**2
            )/bins
            output[j, i] = output[i,j]
    return output

def ratio_matrix(data_vector, bins):
    n_bins = data_vector.shape[1]
    output = np.zeros((n_bins, n_bins))

    data_vector = mean_substract(data_vector)
    for i in range(n_bins):
        for j in range(n_bins):
            if i != j:
                x_white = whitening_step(data_vector, i, j)
                s = np.divide(x_white[:, 0], x_white[:, 1])
                hist_s = np.histogram(s, bins=bins, density=True)
                output[i,j] = np.sum(
                    (hist_s[0] - stats.cauchy.pdf(0.5*(hist_s[1][:-1]+hist_s[1][1:])))**2
                )/bins
    return output

def epsilon_tot_el(matrix, e):
    return np.sum(matrix[e, :])

def epsilon_tot(matrix):
    return np.array(
        [epsilon_tot_el(matrix, e) for e in range(matrix.shape[0])]
    )


# %%
gaussian_xi_pm = stats.multivariate_normal(mean=np.zeros(xi_pm.shape[1]), cov=cov_xi_pm).rvs(size=350)

# %%
#Calibration of the number of bins using Gaussian samples
nbins = 35

sum_mat_gaussian = sum_matrix(gaussian_xi_pm, bins=nbins)
prod_mat_gaussian = prod_matrix(gaussian_xi_pm, bins=nbins)
ratio_mat_gaussian = ratio_matrix(gaussian_xi_pm, bins=nbins)

plt.figure(figsize=(10, 3))

plt.subplot(131)
plt.imshow(sum_mat_gaussian, cmap='seismic')
plt.gca().set_aspect('equal')
plt.xticks([10, 30], labels=[r'$\xi_+(\vartheta)$', r'$\xi_-(\vartheta)$'])
plt.yticks([10, 30], labels=[r'$\xi_+(\vartheta)$', r'$\xi_-(\vartheta)$'])
plt.title(r"$\mathbf{S}^+_{\rm cal}$")
plt.colorbar(shrink=0.8)

plt.subplot(132)
plt.imshow(prod_mat_gaussian, cmap='seismic')
plt.gca().set_aspect('equal')
plt.xticks([10, 30], labels=[r'$\xi_+(\vartheta)$', r'$\xi_-(\vartheta)$'])
plt.yticks([10, 30], labels=[r'$\xi_+(\vartheta)$', r'$\xi_-(\vartheta)$'])
plt.title(r"$\mathbf{S}^*_{\rm cal}$")
plt.colorbar(shrink=0.8)

plt.subplot(133)
plt.imshow(ratio_mat_gaussian, cmap='seismic')
plt.gca().set_aspect('equal')
plt.xticks([10, 30], labels=[r'$\xi_+(\vartheta)$', r'$\xi_-(\vartheta)$'])
plt.yticks([10, 30], labels=[r'$\xi_+(\vartheta)$', r'$\xi_-(\vartheta)$'])
plt.title(r"$\mathbf{S}^\div_{\rm cal}$")
plt.colorbar(shrink=0.8)

plt.tight_layout()
plt.show()
# %%
sum_mat = sum_matrix(xi_pm, nbins)
prod_mat = prod_matrix(xi_pm, nbins)
ratio_mat = ratio_matrix(xi_pm, nbins)

plt.rcParams.update({
    "text.usetex": True,
    "axes.labelsize": 16,  # Adjust as needed
    "axes.titlesize": 18,  # Adjust as needed
    "xtick.labelsize": 16,  # Adjust as needed
    "ytick.labelsize": 16,  # Adjust as needed
    "legend.fontsize": 14,  # Adjust as needed
    "figure.figsize": (15, 8),  # Adjust as needed
    "figure.dpi": 600  # Adjust as needed
})

plt.figure(figsize=(10, 3))

plt.subplot(131)
plt.imshow(sum_mat, cmap='seismic')
plt.gca().set_aspect('equal')
plt.xticks([10, 30], labels=[r'$\xi_+(\vartheta)$', r'$\xi_-(\vartheta)$'])
plt.yticks([10, 30], labels=[r'$\xi_+(\vartheta)$', r'$\xi_-(\vartheta)$'])
plt.title(r"$\mathbf{S}^+$")
plt.colorbar(shrink=0.8)

plt.subplot(132)
plt.imshow(prod_mat, cmap='seismic')
plt.gca().set_aspect('equal')
plt.xticks([10, 30], labels=[r'$\xi_+(\vartheta)$', r'$\xi_-(\vartheta)$'])
plt.yticks([10, 30], labels=[r'$\xi_+(\vartheta)$', r'$\xi_-(\vartheta)$'])
plt.title(r"$\mathbf{S}^*$")
plt.colorbar(shrink=0.8)

plt.subplot(133)
plt.imshow(ratio_mat, cmap='seismic')
plt.gca().set_aspect('equal')
plt.xticks([10, 30], labels=[r'$\xi_+(\vartheta)$', r'$\xi_-(\vartheta)$'])
plt.yticks([10, 30], labels=[r'$\xi_+(\vartheta)$', r'$\xi_-(\vartheta)$'])
plt.title(r"$\mathbf{S}^\div$")
plt.colorbar(shrink=0.8)

plt.tight_layout()
plt.savefig('figures/chap4/transcovariances_unions_3500.pdf', bbox_inches='tight')
plt.savefig('figures/chap4/transcovariances_unions_3500.png', bbox_inches='tight')
plt.show()

# %%
nbins = 35

epsilon_tot_sum = epsilon_tot(sum_mat_gaussian)
epsilon_tot_tau_sum = epsilon_tot(sum_mat)
epsilon_tot_prod = epsilon_tot(prod_mat_gaussian)
epsilon_tot_tau_prod = epsilon_tot(prod_mat)
epsilon_tot_ratio = epsilon_tot(ratio_mat_gaussian)
epsilon_tot_tau_ratio = epsilon_tot(ratio_mat)

# %%
plt.figure(figsize=(15, 5))

plt.subplot(131)

plt.plot(epsilon_tot_tau_sum, c='C1', label=r'Total non-Gaussianity $\epsilon^{\rm tot, +}_e$')
plt.plot(epsilon_tot_sum, c='C0')
plt.fill_between(np.arange(2*num_bins), np.zeros(2*num_bins), epsilon_tot_sum, color='C0', alpha=0.3, label=r'Shot noise level')
plt.ylabel(r'$\epsilon^{\rm tot, +}_e$', fontsize=18)
plt.xlabel('Data vector index')
plt.legend(fontsize=16, loc="lower center")

plt.subplot(132)

plt.plot(epsilon_tot_tau_prod, c='C1', label=r'Total non-Gaussianity $\epsilon^{\rm tot, *}_e$')
plt.plot(epsilon_tot_prod, c='C0')
plt.fill_between(np.arange(2*num_bins), np.zeros(2*num_bins), epsilon_tot_prod, color='C0', alpha=0.3, label=r'Shot noise level')
plt.ylabel(r'$\epsilon^{\rm tot, *}_e$', fontsize=18)
plt.xlabel('Data vector index')
plt.legend(fontsize=16, loc="lower center")

plt.subplot(133)

plt.plot(epsilon_tot_tau_ratio, c='C1', label=r'Total non-Gaussianity $\epsilon^{\rm tot, \div}_e$')
plt.plot(epsilon_tot_ratio, c='C0')
plt.fill_between(np.arange(2*num_bins), np.zeros(2*num_bins), epsilon_tot_ratio, color='C0', alpha=0.3, label=r'Shot noise level')
plt.ylabel(r'$\epsilon^{\rm tot, \div}_e$', fontsize=18)
plt.xlabel('Data vector index')
plt.legend(fontsize=16, loc="lower center")

plt.tight_layout()
plt.savefig('figures/chap4/total_non_gaussianity_unions_3500.pdf', bbox_inches='tight')
plt.savefig('figures/chap4/total_non_gaussianity_unions_3500.png', bbox_inches='tight')
plt.show()

# %%
# Iterate the same codes for the harmonic space data vector
gaussian_cls_ee = stats.multivariate_normal(mean=np.zeros(cls_ee.shape[1]), cov=cov_cl).rvs(size=350)

# %%
#Calibration of the number of bins using Gaussian samples
nbins = 35

sum_mat_gaussian = sum_matrix(gaussian_cls_ee, bins=nbins)
prod_mat_gaussian = prod_matrix(gaussian_cls_ee, bins=nbins)
ratio_mat_gaussian = ratio_matrix(gaussian_cls_ee, bins=nbins)

plt.figure(figsize=(10, 3))

plt.subplot(131)
plt.imshow(sum_mat_gaussian, cmap='seismic')
plt.gca().set_aspect('equal')
plt.xticks([16], labels=[r'$C_\ell^{EE}$'])
plt.yticks([16], labels=[r'$C_\ell^{EE}$'])
plt.title(r"$\mathbf{S}^+_{\rm cal}$")
plt.colorbar(shrink=0.8)

plt.subplot(132)
plt.imshow(prod_mat_gaussian, cmap='seismic')
plt.gca().set_aspect('equal')
plt.xticks([16], labels=[r'$C_\ell^{EE}$'])
plt.yticks([16], labels=[r'$C_\ell^{EE}$'])
plt.title(r"$\mathbf{S}^*_{\rm cal}$")
plt.colorbar(shrink=0.8)

plt.subplot(133)
plt.imshow(ratio_mat_gaussian, cmap='seismic')
plt.gca().set_aspect('equal')
plt.xticks([16], labels=[r'$C_\ell^{EE}$'])
plt.yticks([16], labels=[r'$C_\ell^{EE}$'])
plt.title(r"$\mathbf{S}^\div_{\rm cal}$")
plt.colorbar(shrink=0.8)

plt.tight_layout()
plt.show()

# %%
# %%
sum_mat = sum_matrix(cls_ee, nbins)
prod_mat = prod_matrix(cls_ee, nbins)
ratio_mat = ratio_matrix(cls_ee, nbins)

plt.rcParams.update({
    "text.usetex": True,
    "axes.labelsize": 16,  # Adjust as needed
    "axes.titlesize": 18,  # Adjust as needed
    "xtick.labelsize": 16,  # Adjust as needed
    "ytick.labelsize": 16,  # Adjust as needed
    "legend.fontsize": 14,  # Adjust as needed
    "figure.figsize": (15, 8),  # Adjust as needed
    "figure.dpi": 600  # Adjust as needed
})

plt.figure(figsize=(10, 3))

plt.subplot(131)
plt.imshow(sum_mat, cmap='seismic')
plt.gca().set_aspect('equal')
plt.xticks([16], labels=[r'$C_\ell^{EE}$'])
plt.yticks([16], labels=[r'$C_\ell^{EE}$'])
plt.title(r"$\mathbf{S}^+$")
plt.colorbar(shrink=0.8)

plt.subplot(132)
plt.imshow(prod_mat, cmap='seismic')
plt.gca().set_aspect('equal')
plt.xticks([16], labels=[r'$C_\ell^{EE}$'])
plt.yticks([16], labels=[r'$C_\ell^{EE}$'])
plt.title(r"$\mathbf{S}^*$")
plt.colorbar(shrink=0.8)

plt.subplot(133)
plt.imshow(ratio_mat, cmap='seismic')
plt.gca().set_aspect('equal')
plt.xticks([16], labels=[r'$C_\ell^{EE}$'])
plt.yticks([16], labels=[r'$C_\ell^{EE}$'])
plt.title(r"$\mathbf{S}^\div$")
plt.colorbar(shrink=0.8)

plt.tight_layout()
plt.savefig('figures/chap4/transcovariances_unions_3500_harmonic.pdf', bbox_inches='tight')
plt.savefig('figures/chap4/transcovariances_unions_3500_harmonic.png', bbox_inches='tight')
plt.show()

# %%
nbins = 35

epsilon_tot_sum = epsilon_tot(sum_mat_gaussian)
epsilon_tot_tau_sum = epsilon_tot(sum_mat)
epsilon_tot_prod = epsilon_tot(prod_mat_gaussian)
epsilon_tot_tau_prod = epsilon_tot(prod_mat)
epsilon_tot_ratio = epsilon_tot(ratio_mat_gaussian)
epsilon_tot_tau_ratio = epsilon_tot(ratio_mat)

# %%
plt.figure(figsize=(15, 5))

plt.subplot(131)

plt.plot(epsilon_tot_tau_sum, c='C1', label=r'Total non-Gaussianity $\epsilon^{\rm tot, +}_e$')
plt.plot(epsilon_tot_sum, c='C0')
plt.fill_between(np.arange(num_bins_cl), np.zeros(num_bins_cl), epsilon_tot_sum, color='C0', alpha=0.3, label=r'Shot noise level')
plt.ylabel(r'$\epsilon^{\rm tot, +}_e$', fontsize=18)
plt.xlabel('Data vector index')
plt.legend(fontsize=16, loc="lower center")

plt.subplot(132)

plt.plot(epsilon_tot_tau_prod, c='C1', label=r'Total non-Gaussianity $\epsilon^{\rm tot, *}_e$')
plt.plot(epsilon_tot_prod, c='C0')
plt.fill_between(np.arange(num_bins_cl), np.zeros(num_bins_cl), epsilon_tot_prod, color='C0', alpha=0.3, label=r'Shot noise level')
plt.ylabel(r'$\epsilon^{\rm tot, *}_e$', fontsize=18)
plt.xlabel('Data vector index')
plt.legend(fontsize=16, loc="lower center")

plt.subplot(133)

plt.plot(epsilon_tot_tau_ratio, c='C1', label=r'Total non-Gaussianity $\epsilon^{\rm tot, \div}_e$')
plt.plot(epsilon_tot_ratio, c='C0')
plt.fill_between(np.arange(num_bins_cl), np.zeros(num_bins_cl), epsilon_tot_ratio, color='C0', alpha=0.3, label=r'Shot noise level')
plt.ylabel(r'$\epsilon^{\rm tot, \div}_e$', fontsize=18)
plt.xlabel('Data vector index')
plt.legend(fontsize=16, loc="lower center")

plt.tight_layout()
plt.savefig('figures/chap4/total_non_gaussianity_unions_3500_harmonic.pdf', bbox_inches='tight')
plt.savefig('figures/chap4/total_non_gaussianity_unions_3500_harmonic.png', bbox_inches='tight')
plt.show()

# %%
