"""
Script reproducing plots for Guerrini et al. (2025).
Create covariance comparison plots for the different methods.
"""
# %%
# if interactive
import os
import sys
import logging
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
import seaborn as sns

# Your Import here
from shear_psf_leakage.rho_tau_stat import RhoStat, TauStat, PSFErrorFit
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

    snakemake = snakemake_interactive('cov_comparison', workdir="../")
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
def flip_figautolayout():
    plt.rcParams.update(
        {
            "figure.autolayout": not plt.rcParams["figure.autolayout"]
        }
    )
    print(f"figure.autolayout set to {plt.rcParams['figure.autolayout']}")

# %%
version = 'SP_v1.3_LFmask_8k'
base_dir = './data/tau_stats_paper/'
cov_tau_sim = np.load(base_dir+'/cov_tau_'+version+'_sim.npy')
cov_tau_jk = np.load(base_dir+'/cov_tau_'+version+'.npy')
cov_tau_th = np.load(base_dir+'/cov_tau_'+version+'_th.npy')

# %%
#Correlation matrix

corr_tau_sim = np.array(
    [[1/(cov_tau_sim[i,i]*cov_tau_sim[j,j]) for i in range(60)] for j in range(60)]
)

corr_tau_jk = np.array(
    [[1/(cov_tau_jk[i,i]*cov_tau_jk[j,j]) for i in range(60)] for j in range(60)]
)

corr_tau_th = np.array(
    [[1/(cov_tau_th[i,i]*cov_tau_th[j,j]) for i in range(60)] for j in range(60)]
)

corr_tau_sim = cov_tau_sim*np.sqrt(corr_tau_sim)
corr_tau_jk = cov_tau_jk*np.sqrt(corr_tau_jk)
corr_tau_th = cov_tau_th*np.sqrt(corr_tau_th)

# %%
flip_figautolayout()

fig, axs = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

# First subplot
im1 = axs[2].imshow(corr_tau_sim, cmap='seismic', vmin=-1, vmax=1)
axs[2].set_title('Correlation from simulations')
axs[2].set_aspect('equal')  # Set equal aspect ratio
axs[2].set_yticks(np.array([10, 30, 50]))
axs[2].set_yticklabels([r"$\tau_0(\vartheta)$", r"$\tau_2(\vartheta)$", r"$\tau_5(\vartheta)$"])
axs[2].set_xticks(np.array([10, 30, 50]))
axs[2].set_xticklabels([r"$\tau_0(\vartheta)$", r"$\tau_2(\vartheta)$", r"$\tau_5(\vartheta)$"])

# Second subplot

im2 = axs[1].imshow(corr_tau_jk, cmap='seismic', vmin=-1, vmax=1)
axs[1].set_title("Correlation from jackknife")
axs[1].set_aspect('equal')  # Set equal aspect ratio
axs[1].set_xticks(np.array([10, 30, 50]))
axs[1].set_xticklabels([r"$\tau_0(\vartheta)$", r"$\tau_2(\vartheta)$", r"$\tau_5(\vartheta)$"])

# Third subplot

im3 = axs[0].imshow(corr_tau_th, cmap='seismic', vmin=-1, vmax=1)
axs[0].set_title("Semi-analytical correlation")
axs[0].set_aspect('equal')  # Set equal aspect ratio
axs[0].set_xticks(np.array([10, 30, 50]))
axs[0].set_xticklabels([r"$\tau_0(\vartheta)$", r"$\tau_2(\vartheta)$", r"$\tau_5(\vartheta)$"])

plt.subplots_adjust(wspace=0.)
fig.colorbar(im2, ax = axs, orientation="vertical", shrink=0.85, pad=0.01)

#plt.tight_layout()

plt.savefig("figures/chap4/corr_tau_"+version+".pdf", bbox_inches='tight')
plt.show()

flip_figautolayout()

# %%
#Plot the diagonal of each covariance matrix
shot_noise = np.load(f'{base_dir}/cov_shot_noise.npy')
mixed_term = np.load(f'{base_dir}/cov_mixed_term.npy')
cv_rho_p = np.load(f'{base_dir}/cov_cv_rho_p.npy')
cv_tau_p = np.load(f'{base_dir}/cov_cv_tau_p.npy')
cv_m = np.load(f'{base_dir}/cov_cv_m.npy')

rho_stats = fits.getdata(f'{base_dir}/rho_stats_{version}.fits')
bins = rho_stats['theta']

plt.figure(figsize=(10, 8))


plt.subplot(311)
plt.plot(bins, np.diag(cov_tau_sim)[0:20], label='Simulations', color='C0')
plt.plot(bins, np.diag(cov_tau_jk)[0:20], label='Jackknife', color='C1')
plt.plot(bins, np.diag(cov_tau_th)[0:20], label='Semi-analytical', color='C2')
plt.plot(bins, np.diag(shot_noise)[0:20], color='black', linestyle='-')
plt.plot(bins, np.diag(mixed_term)[0:20], color='black', linestyle='--')
plt.plot(bins, np.diag(cv_rho_p)[0:20], color='grey', linestyle='--')
plt.plot(bins, np.diag(cv_tau_p)[0:20], color='grey', linestyle='-.')
plt.plot(bins, np.diag(cv_m)[0:20], color='grey', linestyle=':')
plt.ylabel(r"$\mathbf{C}(\tau_0(\vartheta_i), \tau_0(\vartheta_i))$")
plt.legend()
plt.yscale('log')
plt.xscale('log')
plt.setp(plt.gca().get_xticklabels(), visible=False)

plt.subplot(312, sharex=plt.gca())
plt.plot(bins, np.diag(cov_tau_sim)[20:40], color='C0')
plt.plot(bins, np.diag(cov_tau_jk)[20:40], color='C1')
plt.plot(bins, np.diag(cov_tau_th)[20:40], color='C2')
plt.plot(bins, np.diag(shot_noise)[20:40], label='Shot noise', color='black', linestyle='-')
plt.plot(bins, np.diag(mixed_term)[20:40], label='Mixed term', color='black', linestyle='--')
plt.plot(bins, np.diag(cv_rho_p)[20:40], label=r'Cosmic variance $\rho_+$', color='grey', linestyle='--')
plt.plot(bins, np.diag(cv_tau_p)[20:40], label=r'Cosmic variance $\tau_+$', color='grey', linestyle='-.')
plt.plot(bins, np.diag(cv_m)[20:40], label=r'Cosmic variance $-$', color='grey', linestyle=':')
plt.yscale('log')
plt.xscale('log')
plt.ylabel(r"$\mathbf{C}(\tau_2(\vartheta_i), \tau_2(\vartheta_i))$")
plt.setp(plt.gca().get_xticklabels(), visible=False)
plt.legend(fontsize=10)

plt.subplot(313, sharex=plt.gca())
plt.plot(bins, np.diag(cov_tau_sim)[40:60], label='Simulations', color='C0')
plt.plot(bins, np.diag(cov_tau_jk)[40:60], label='Jackknife', color='C1')
plt.plot(bins, np.diag(cov_tau_th)[40:60], label='Semi-analytical', color='C2')
plt.plot(bins, np.diag(shot_noise)[40:60], label='Shot noise', color='black', linestyle='-')
plt.plot(bins, np.diag(mixed_term)[40:60], label='Mixed term', color='black', linestyle='--')
plt.plot(bins, np.diag(cv_rho_p)[40:60], label=r'Cosmic variance $\rho_+$', color='grey', linestyle='--')
plt.plot(bins, np.diag(cv_tau_p)[40:60], label=r'Cosmic variance $\tau_+$', color='grey', linestyle='-.')
plt.plot(bins, np.diag(cv_m)[40:60], label=r'Cosmic variance $-$', color='grey', linestyle=':')
plt.yscale('log')
plt.xscale('log')
plt.ylabel(r"$\mathbf{C}(\tau_5(\vartheta_i), \tau_5(\vartheta_i))$")

plt.xlabel(r"Angular bin $\vartheta_i$ (arcmin)")
plt.subplots_adjust(hspace=0)

plt.savefig("figures/chap4/diag_cov_tau_"+version+".pdf", bbox_inches='tight')
plt.show()

# %%
#Inference of the xi_sys parameters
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

# %%
path_rho = 'rho_stats_'+version+'.fits'
path_tau = 'tau_stats_'+version+'.fits'
path_cov_tau_sim = 'cov_tau_'+version+'_sim.npy'
path_cov_tau_jk = 'cov_tau_'+version+'.npy'
path_cov_tau_th = 'cov_tau_'+version+'_th.npy'
path_cov_rho = 'cov_rho_'+version+'.npy'

psf_fitter = PSFErrorFit(rho_stats_handler, tau_stats_handler, base_dir)

psf_fitter.load_rho_stat(path_rho)
psf_fitter.load_tau_stat(path_tau)

psf_fitter.load_covariance(path_cov_tau_sim, cov_type='tau')
psf_fitter.load_covariance(path_cov_rho, cov_type='rho')

plt.figure()

params = psf_fitter.get_least_squares_params(npatch=300, apply_debias=True)
print("Simulation params:", params)
xi_sys = psf_fitter.compute_xi_psf_sys(params)
plt.plot(psf_fitter.rho_stat_handler.rho_stats['theta'], xi_sys, c='C0', label='Simulation')

psf_fitter.load_covariance(path_cov_tau_jk, cov_type='tau')

params = psf_fitter.get_least_squares_params(npatch=150, apply_debias=True)
xi_sys = psf_fitter.compute_xi_psf_sys(params)
print("Jackknife params:", params)
plt.plot(psf_fitter.rho_stat_handler.rho_stats['theta'], xi_sys, c='C1', label='Jackknife')

psf_fitter.load_covariance(path_cov_tau_th, cov_type='tau')

params = psf_fitter.get_least_squares_params(npatch=80, apply_debias=False)
xi_sys = psf_fitter.compute_xi_psf_sys(params)
print("Theory params:", params)
plt.plot(psf_fitter.rho_stat_handler.rho_stats['theta'], xi_sys, c='C2', label='Theory')

plt.legend()
plt.xscale('log')
plt.yscale('log')
plt.xlabel(r'$\theta$ (arcmin)')
plt.ylabel(r'$\xi_{\rm PSF}$')

plt.show()

# %%
test_sim=False
test_jk=False
test_th=False
#Let's do the inference to have error bars
if os.path.exists(base_dir+'/samples_sim_lq_'+version+'.npy') and not test_sim:
    samples_sim_lq = np.load(base_dir+'/samples_sim_lq_'+version+'.npy')
    psf_fitter.load_covariance(path_cov_tau_sim, cov_type='tau')
    print('Chi2 Simulation:', psf_fitter.eval_chi_square(np.percentile(samples_sim_lq, 50, axis=0), npatch=300, apply_debias=True))
else:
    psf_fitter.load_covariance(path_cov_tau_sim, cov_type='tau')
    samples_sim_lq, _,_ = psf_fitter.get_least_squares_params_samples(npatch=300, apply_debias=True)

if os.path.exists(base_dir+'/samples_jk_lq_'+version+'.npy') and not test_jk:
    samples_jk_lq = np.load(base_dir+'/samples_jk_lq_'+version+'.npy')
    psf_fitter.load_covariance(path_cov_tau_jk, cov_type='tau')
    print('Chi2 Jackknife:', psf_fitter.eval_chi_square(np.percentile(samples_jk_lq, 50, axis=0), npatch=150, apply_debias=True))
else:
    psf_fitter.load_covariance(path_cov_tau_jk, cov_type='tau')
    samples_jk_lq, _,_ = psf_fitter.get_least_squares_params_samples(npatch=150, apply_debias=True)

if os.path.exists(base_dir+'/samples_th_lq_'+version+'.npy') and not test_th:
    samples_th_lq = np.load(base_dir+'/samples_th_lq_'+version+'.npy')
    psf_fitter.load_covariance(path_cov_tau_th, cov_type='tau')
    print('Chi2 Theory:', psf_fitter.eval_chi_square(np.percentile(samples_th_lq, 50, axis=0), npatch=300, apply_debias=False))
else:
    psf_fitter.load_covariance(path_cov_tau_th, cov_type='tau')
    samples_th_lq, _,_ = psf_fitter.get_least_squares_params_samples(npatch=80, apply_debias=False)


# %%
np.save(base_dir+'/samples_sim_lq_'+version+'.npy', samples_sim_lq)
np.save(base_dir+'/samples_jk_lq_'+version+'.npy', samples_jk_lq)
np.save(base_dir+'/samples_th_lq_'+version+'.npy', samples_th_lq)


# %%
g = plots.get_subplot_plotter()

g.settings.figure_legend_frame = False
g.settings.alpha_filled_add=0.4

# Legend text size
g.settings.legend_fontsize = 18

# Tick label size (x and y tick numbers)
g.settings.axes_fontsize = 14

# Axis label size (the alpha, beta, eta labels)
g.settings.axes_labelsize = 18

samples_sim_gd = MCSamples(samples=samples_sim_lq, names=[r"\alpha", r"\beta", r"\eta"], labels=[r"\alpha", r"\beta", r"\eta"])
samples_jk_gd = MCSamples(samples=samples_jk_lq, names=[r"\alpha", r"\beta", r"\eta"], labels=[r"\alpha", r"\beta", r"\eta"])
samples_th_gd = MCSamples(samples=samples_th_lq, names=[r"\alpha", r"\beta", r"\eta"], labels=[r"\alpha", r"\beta", r"\eta"])

g.triangle_plot([samples_sim_gd, samples_jk_gd, samples_th_gd],
                filled=True,
                legend_labels=[r'Simulation LS', r'Jackknife LS', r'Semi-analytical LS'],
                legend_loc='upper right',
                line_args=[
                    {'color': 'C0'},
                    {'color': 'C1'},
                    {'color': 'C2'}
                ],
                contour_colors=['C0', 'C1', 'C2'])

plt.savefig("figures/chap4/contours_lq_"+version+".pdf")
plt.show()

# %%
plt.figure(figsize=(15, 8))

samples = [samples_sim_lq, samples_jk_lq, samples_th_lq]
colors = ['C0', 'C1', 'C2']
labels = ['Simulation LS', 'Jackknife LS', 'Semi-analytical LS']

for sample, color, label in zip(samples, colors, labels):
    quant = 0.84
    quantiles = [1-quant, quant]
    nbins = psf_fitter.rho_stat_handler._treecorr_config['nbins']
    xi_psf_sys_samples = np.array([]).reshape(0, nbins)
    for i in range(len(sample)):
        xi_psf_sys = psf_fitter.compute_xi_psf_sys(sample[i])
        xi_psf_sys_samples = np.vstack((xi_psf_sys_samples, xi_psf_sys))
    
    xi_psf_sys_mean = np.mean(xi_psf_sys_samples, axis=0)
    xi_psf_sys_quant = np.quantile(xi_psf_sys_samples, quantiles, axis=0)
    theta = psf_fitter.rho_stat_handler.rho_stats['theta']
    plt.plot(theta, xi_psf_sys_mean, c=color, label=label)
    plt.plot(theta, xi_psf_sys_quant[0], c=color, ls='--')
    plt.plot(theta, xi_psf_sys_quant[1], c=color, ls='--')
    plt.fill_between(theta, xi_psf_sys_quant[0], xi_psf_sys_quant[1], color=color, alpha=0.1)

if os.path.exists(base_dir+'/xi_plus_'+version+'.fits'):
    xi_plus = fits.getdata(base_dir+'/xi_plus_'+version+'.fits')
    plt.plot(xi_plus['ANG'], xi_plus['VALUE'], c='k', ls='-.', label=r"$\xi^{\gamma \gamma}_+(\vartheta)$")
else:
    raise ValueError("xi_plus file not found")

plt.xscale('log')
plt.yscale('log')
plt.xlabel(r'$\vartheta$ (arcmin)', fontsize=16)
plt.ylabel(r'$\xi_{+}(\vartheta)$', fontsize=16)
plt.legend(fontsize=16)
plt.title("Systematic error at 68\% level", fontsize=16)
plt.xticks(fontsize=16)
plt.yticks(fontsize=16)
plt.savefig("figures/chap4/xi_sys_lq_"+version+".pdf", bbox_inches='tight')
plt.show()

# %%
samples = [samples_sim_lq, samples_jk_lq, samples_th_lq]
colors = ['C0', 'C1', 'C2']
labels = ['Simulation', 'Jackknife', 'Semi-analytical']


rho_matrix = psf_fitter.build_rho_matrix()
tau_true = psf_fitter.build_tau_vec().reshape((3, 20))
tau_error = np.array([
    np.diag(cov_tau_sim[0:20, 0:20]),
    np.diag(cov_tau_sim[20:40, 20:40]),
    np.diag(cov_tau_sim[40:60, 40:60])
])
theta = psf_fitter.rho_stat_handler.rho_stats['theta']

best_fit_sim = np.reshape(rho_matrix @ samples_sim_lq.T, (3, -1, 10000))
best_fit_jk = np.reshape(rho_matrix @ samples_jk_lq.T, (3, -1, 10000))
best_fit_th = np.reshape(rho_matrix @ samples_th_lq.T, (3, -1, 10000))

tau_sim = np.quantile(best_fit_sim, [0.16, 0.5, 0.84], axis=2)
tau_jk = np.quantile(best_fit_jk, [0.16, 0.5, 0.84], axis=2)
tau_th = np.quantile(best_fit_th, [0.16, 0.5, 0.84], axis=2)

plt.figure(figsize=(15, 8))

plt.subplot(131)

plt.errorbar(theta, yerr=np.sqrt(tau_error[0]) , y=tau_true[0], c='k', label='True', capsize=2)
plt.plot(theta, tau_sim[1, 0, :], c='C0', label='Simulations')
plt.plot(theta, tau_sim[0, 0, :], c='C0', ls='--')
plt.plot(theta, tau_sim[2, 0, :], c='C0', ls='--')
plt.fill_between(theta, tau_sim[0][0], tau_sim[2][0], color='blue', alpha=0.1)
plt.plot(theta, tau_jk[1, 0, :], c='C1', label='Jackknife')
plt.plot(theta, tau_jk[0, 0, :], c='C1', ls='--')
plt.plot(theta, tau_jk[2, 0, :], c='C1', ls='--')
plt.fill_between(theta, tau_jk[0][0], tau_jk[2][0], color='red', alpha=0.1)
plt.plot(theta, tau_th[1, 0, :], c='C2', label='Semi-analytical')
plt.plot(theta, tau_th[0, 0, :], c='C2', ls='--')
plt.plot(theta, tau_th[2, 0, :], c='C2', ls='--')
plt.fill_between(theta, tau_th[0][0], tau_th[2][0], color='green', alpha=0.1)
plt.xlabel(r'$\vartheta$ (arcmin)', fontsize=20)
plt.ylabel(r'$\tau_0(\vartheta) \times 10^{-5}$', fontsize=20)
plt.xscale('log')
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
ax = plt.gca()
ax.yaxis.get_offset_text().set_visible(False)

plt.subplot(132)

plt.errorbar(theta, yerr=np.sqrt(tau_error[1])*theta , y=tau_true[1]*theta, c='k', label='True', capsize=2)
plt.plot(theta, tau_sim[1, 1, :]*theta, c='C0', label='Simulations')
plt.plot(theta, tau_sim[0, 1, :]*theta, c='C0', ls='--')
plt.plot(theta, tau_sim[2, 1, :]*theta, c='C0', ls='--')
plt.fill_between(theta, tau_sim[0][1]*theta, tau_sim[2][1]*theta, color='blue', alpha=0.1)
plt.plot(theta, tau_jk[1, 1, :]*theta, c='C1', label='Jackknife')
plt.plot(theta, tau_jk[0, 1,:]*theta, c='C1', ls='--')
plt.plot(theta, tau_jk[2, 1, :]*theta, c='C1', ls='--')
plt.fill_between(theta, tau_jk[0][1]*theta, tau_jk[2][1]*theta, color='red', alpha=0.1)
plt.plot(theta, tau_th[1, 1, :]*theta, c='C2', label='Semi-analytical')
plt.plot(theta, tau_th[0, 1, :]*theta, c='C2', ls='--')
plt.plot(theta, tau_th[2, 1, :]*theta, c='C2', ls='--')
plt.fill_between(theta, tau_th[0][1]*theta, tau_th[2][1]*theta, color='green', alpha=0.1)
plt.xlabel(r'$\vartheta$ (arcmin)', fontsize=20)
plt.ylabel(r'$\tau_2(\vartheta)\vartheta \times 10^{-6}$', fontsize=20)
plt.xscale('log')
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
ax = plt.gca()
ax.yaxis.get_offset_text().set_visible(False)

plt.subplot(133)

plt.errorbar(theta, yerr=np.sqrt(tau_error[2])*theta , y=tau_true[2]*theta, c='k', label='True', capsize=2)
plt.plot(theta, tau_sim[1, 2, :]*theta, c='C0', label='Simulations')
plt.plot(theta, tau_sim[0, 2, :]*theta, c='C0', ls='--')
plt.plot(theta, tau_sim[2, 2, :]*theta, c='C0', ls='--')
plt.fill_between(theta, tau_sim[0][2]*theta, tau_sim[2][2]*theta, color='blue', alpha=0.1)
plt.plot(theta, tau_jk[1, 2, :]*theta, c='C1', label='Jackknife')
plt.plot(theta, tau_jk[0, 2, :]*theta, c='C1', ls='--')
plt.plot(theta, tau_jk[2, 2, :]*theta, c='C1', ls='--')
plt.fill_between(theta, tau_jk[0][2]*theta, tau_jk[2][2]*theta, color='red', alpha=0.1)
plt.plot(theta, tau_th[1, 2, :]*theta, c='C2', label='Semi-analytical')
plt.plot(theta, tau_th[0, 2, :]*theta, c='C2', ls='--')
plt.plot(theta, tau_th[2, 2, :]*theta, c='C2', ls='--')
plt.fill_between(theta, tau_th[0][2]*theta, tau_th[2][2]*theta, color='green', alpha=0.1)
plt.xlabel(r'$\vartheta$ (arcmin)', fontsize=20)
plt.ylabel(r'$\tau_5(\vartheta)\vartheta \times 10^{-5}$', fontsize=20)
plt.xscale('log')
plt.xticks(fontsize=18)
plt.yticks(fontsize=18)
ax = plt.gca()
ax.yaxis.get_offset_text().set_visible(False)


plt.tight_layout()
plt.legend(bbox_to_anchor=(0.7, 0.3), fontsize=18)

plt.savefig("figures/chap4/best_fit_"+version+".pdf")
plt.show()

# %%
from scipy.optimize import curve_fit

def get_degeneracy_direction(samples):
    alpha_samples = samples[:, 0]
    eta_samples = samples[:, 2]

    def objective(x, a, b):
        return a*x + b
    
    popt, _ = curve_fit(objective, alpha_samples, eta_samples)

    return popt

get_degeneracy_direction(samples_sim_lq)

plt.figure()

plt.scatter(samples_sim_lq[:, 0], samples_sim_lq[:, 2], c='b', label='Simulation', alpha=0.1)
x = np.linspace(-0.01, 0.05)
a, b = get_degeneracy_direction(samples_sim_lq)
plt.plot(x, a*x + b, c='black', label='Best-fit')
plt.legend()
plt.show()


# %%
from matplotlib.gridspec import GridSpec
from PIL import Image

samples_sim_alpha_eta = MCSamples(samples=samples_sim_lq[:, (0, 2)], names=[r"\alpha", r"\eta"], labels=[r"\alpha", r"\eta"])

best_fit = np.percentile(samples_sim_lq, 50, axis=0)
# Filled 2D comparison plot with legend
fig = plt.figure(figsize=(15, 15))

gs = GridSpec(4, 3, figure=fig)

g = plots.get_subplot_plotter()
with tempfile.NamedTemporaryFile(suffix='.png') as temp_plot_file:
    g.plot_2d([samples_sim_alpha_eta], r'\alpha', r'\eta', filled=True)

    x = np.linspace(-0.05, 0.05)
    a, b = get_degeneracy_direction(samples_sim_lq)
    plt.plot(x, a*x + b, c='black', label='Best-fit', lw=0.5)

    g.add_x_marker(best_fit[0], color='black')
    g.add_y_marker(best_fit[2], color='black', ls='-.')
    g.add_legend(['Simulation LS'], colored_text=True);
    g.fig.savefig(temp_plot_file.name, dpi=600)
    temp_plot_file.seek(0)
    getdist_img = Image.open(temp_plot_file.name)

ax1 =  fig.add_subplot(gs[0:3, 0])
ax1.imshow(getdist_img)
ax1.axis('off')

ax2 = fig.add_subplot(gs[0, 1:])

eta_min = np.percentile(samples_sim_lq[:, 2], 5, axis=0)
eta_max = np.percentile(samples_sim_lq[:, 2], 95, axis=0)
range_eta = np.linspace(eta_min, eta_max, 5)

for eta in range_eta:
    xi_psf_sys = psf_fitter.compute_xi_psf_sys([best_fit[0], best_fit[1], eta])
    ax2.plot(theta, xi_psf_sys, label=r"$\eta = {:.3f}$".format(eta))

ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.set_ylabel(r'$\xi_{\rm PSF, sys}(\vartheta)$', fontsize=16)
ax2.legend(fontsize = 12, loc='lower left')
ax2.tick_params(axis='both', which='major', labelsize=14)
ax2.text(0.7, 0.9, r'$\alpha = {:.3f}$, dashed line'.format(best_fit[0]), transform=ax2.transAxes, fontsize=12)

ax3 = fig.add_subplot(gs[1, 1:])

alpha_min = -0.01
alpha_max = 0.03
range_alpha = np.linspace(alpha_min, alpha_max, 10)

for alpha in range_alpha:
    xi_psf_sys = psf_fitter.compute_xi_psf_sys([alpha, best_fit[1], best_fit[2]])
    ax3.plot(theta, xi_psf_sys, label=r"$\alpha = {:.3f}$".format(alpha))

ax3.set_xscale('log')
ax3.set_yscale('log')
ax3.set_ylabel(r'$\xi_{\rm PSF, sys}(\vartheta)$', fontsize=16)
ax3.legend(fontsize = 12, loc='lower left')
ax3.tick_params(axis='both', which='major', labelsize=14)
ax3.text(0.7, 0.9, r'$\eta = {:.3f}$, dotted-dashed line'.format(best_fit[2]), transform=ax3.transAxes, fontsize=12)

axs4 = fig.add_subplot(gs[2, 1:])

alpha_min = np.percentile(samples_sim_lq[:, 0], 5, axis=0)
alpha_max = np.percentile(samples_sim_lq[:, 0], 95, axis=0)
range_alpha = np.linspace(alpha_min, alpha_max, 5)

for alpha in range_alpha:
    eta = a*alpha+b
    xi_psf_sys = psf_fitter.compute_xi_psf_sys([alpha, best_fit[1], eta])
    axs4.plot(theta, xi_psf_sys, label=r"$\alpha = {:.3f}, \eta= {:.3f}$".format(alpha, eta))

axs4.set_xscale('log')
axs4.set_yscale('log')
axs4.set_ylabel(r'$\xi_{\rm PSF, sys}(\vartheta)$', fontsize=16)
axs4.legend(fontsize = 12, loc='lower left')
axs4.tick_params(axis='both', which='major', labelsize=14)
axs4.text(0.7, 0.9, r'$(\alpha,\eta)$-degeneracy, solid line', transform=axs4.transAxes, fontsize=12)

ax5 = fig.add_subplot(gs[3, 1:])

beta_min = np.percentile(samples_sim_lq[:, 1], 5, axis=0)
beta_max = np.percentile(samples_sim_lq[:, 1], 95, axis=0)
range_beta = np.linspace(beta_min, beta_max, 5)

for beta in range_beta:
    xi_psf_sys = psf_fitter.compute_xi_psf_sys([best_fit[0], beta, best_fit[2]])
    ax5.plot(theta, xi_psf_sys, label=r"$\beta = {:.3f}$".format(beta))

ax5.set_xscale('log')
ax5.set_yscale('log')
ax5.set_ylabel(r'$\xi_{\rm PSF, sys}(\vartheta)$', fontsize=16)
ax5.set_xlabel(r'$\vartheta$ (arcmin)', fontsize=16)
ax5.tick_params(axis='both', which='major', labelsize=14)
ax5.legend(fontsize = 12, loc='upper right')

fig.savefig('figures/chap4/dependency_alpha_beta_eta.pdf', bbox_inches='tight')
plt.show()

# %%
# Reproducing the plot with three different cuts

# 1. Get the defeneracy line
g = plots.get_subplot_plotter()

g.plot_2d([samples_sim_alpha_eta], r'\alpha', r'\eta', filled=True)

x = np.linspace(-0.05, 0.05)
a, b = get_degeneracy_direction(samples_sim_lq)
plt.plot(x, a*x + b, c='black', label='Best-fit', lw=0.5)

g.add_x_marker(best_fit[0], color='black')
g.add_y_marker(best_fit[2], color='black', ls='-.')
g.add_legend(['Simulation LS'], colored_text=True)

g.fig.savefig('figures/chap4/degeneracy_alpha_eta.pdf', bbox_inches='tight')

# %%
# 2. Reproduce the ax for the alpha dependency
fig, ax3 = plt.subplots(figsize=(10, 6))

alpha_min = -0.01
alpha_max = 0.03
range_alpha = np.linspace(alpha_min, alpha_max, 10)

for alpha in range_alpha:
    xi_psf_sys = psf_fitter.compute_xi_psf_sys([alpha, best_fit[1], best_fit[2]])
    ax3.plot(theta, xi_psf_sys, label=r"$\alpha = {:.3f}$".format(alpha))

ax3.set_xscale('log')
ax3.set_yscale('log')
ax3.set_ylabel(r'$\xi_{\rm PSF, sys}(\vartheta)$', fontsize=18)
ax3.set_xlabel(r'$\vartheta$ (arcmin)', fontsize=18)
ax3.legend(fontsize = 18, loc='lower left')
ax3.tick_params(axis='both', which='major', labelsize=18)
ax3.text(0.6, 0.9, r'$\eta = {:.3f}$, dotted-dashed line'.format(best_fit[2]), transform=ax3.transAxes, fontsize=18)
ax3.axvline(x=5, color='black', linestyle='--', lw=2)

plt.savefig('figures/chap4/dependency_alpha.pdf', bbox_inches='tight')
plt.show()

# %%
# 3. Reproduce the ax for the beta dependency
fig, ax5 = plt.subplots(figsize=(10, 6))

beta_min = np.percentile(samples_sim_lq[:, 1], 5, axis=0)
beta_max = np.percentile(samples_sim_lq[:, 1], 95, axis=0)
range_beta = np.linspace(beta_min, beta_max, 5)

for beta in range_beta:
    xi_psf_sys = psf_fitter.compute_xi_psf_sys([best_fit[0], beta, best_fit[2]])
    ax5.plot(theta, xi_psf_sys, label=r"$\beta = {:.3f}$".format(beta))

ax5.set_xscale('log')
ax5.set_yscale('log')
ax5.set_ylabel(r'$\xi_{\rm PSF, sys}(\vartheta)$', fontsize=18)
ax5.set_xlabel(r'$\vartheta$ (arcmin)', fontsize=18)
ax5.tick_params(axis='both', which='major', labelsize=18)
ax5.legend(fontsize = 18, loc='upper right')
ax5.axvline(x=5, color='black', linestyle='--', lw=2)

plt.savefig('figures/chap4/dependency_beta.pdf', bbox_inches='tight')
plt.show()

# %%
# 4. Reproduce the ax for the degeneracy line
fig, axs4 = plt.subplots(figsize=(10, 6))

alpha_min = np.percentile(samples_sim_lq[:, 0], 5, axis=0)
alpha_max = np.percentile(samples_sim_lq[:, 0], 95, axis=0)
range_alpha = np.linspace(alpha_min, alpha_max, 5)

for alpha in range_alpha:
    eta = a*alpha+b
    xi_psf_sys = psf_fitter.compute_xi_psf_sys([alpha, best_fit[1], eta])
    axs4.plot(theta, xi_psf_sys, label=r"$\alpha = {:.3f}, \eta= {:.3f}$".format(alpha, eta))

axs4.set_xscale('log')
axs4.set_yscale('log')
axs4.set_ylabel(r'$\xi_{\rm PSF, sys}(\vartheta)$', fontsize=18)
axs4.set_xlabel(r'$\vartheta$ (arcmin)', fontsize=18)
axs4.legend(fontsize = 18, loc='upper right')
axs4.tick_params(axis='both', which='major', labelsize=18)
axs4.axvline(x=5, color='black', linestyle='--', lw=2)

plt.savefig('figures/chap4/dependency_degeneracy.pdf', bbox_inches='tight')
plt.show()

# %%
#Comparison with the samples obtained from MCMC.
nwalkers = 124
nsamples = 10000

npatches = [300, 150, None]
labels = ['Simulation', 'Jackknife', 'Semi-analytical']
path_samples = [
    base_dir+'/samples_sim_emcee_'+version+'.npy',
    base_dir+'/samples_jk_emcee_'+version+'.npy',
    base_dir+'/samples_th_emcee_'+version+'.npy'
]
run_mcmc = [False, False, False]

for label, npatch, path_sample, run in zip(labels, npatches, path_samples, run_mcmc):
    if label == 'Simulation':
        psf_fitter.load_covariance(path_cov_tau_sim, cov_type='tau')
    elif label == 'Jackknife':
        psf_fitter.load_covariance(path_cov_tau_jk, cov_type='tau')
    elif label == 'Semi-analytical':
        psf_fitter.load_covariance(path_cov_tau_th, cov_type='tau')
    if not os.path.exists(path_sample) or run:
        samples, _, _ = psf_fitter.run_chain(
            nwalkers=nwalkers,
            nsamples=nsamples,
            npatch=npatch,
            apply_debias=True if npatch is not None else False,
            savefig=None
        )
    else:
        samples = np.load(path_sample)
    if label=='Simulation':
        samples_sim_emcee = samples
    elif label=='Jackknife':
        samples_jk_emcee = samples
    elif label=='Semi-analytical':
        samples_th_emcee = samples


# %%
np.save(base_dir+'/samples_sim_emcee_'+version+'.npy', samples_sim_emcee)
np.save(base_dir+'/samples_jk_emcee_'+version+'.npy', samples_jk_emcee)
np.save(base_dir+'/samples_th_emcee_'+version+'.npy', samples_th_emcee)

# %%
g = plots.get_subplot_plotter()

g.settings.figure_legend_frame = False
g.settings.alpha_filled_add=0.4

samples_sim_gd = MCSamples(samples=samples_sim_emcee, names=[r"\alpha", r"\beta", r"\eta"], labels=[r"\alpha", r"\beta", r"\eta"])
samples_jk_gd = MCSamples(samples=samples_jk_emcee, names=[r"\alpha", r"\beta", r"\eta"], labels=[r"\alpha", r"\beta", r"\eta"])
samples_th_gd = MCSamples(samples=samples_th_emcee, names=[r"\alpha", r"\beta", r"\eta"], labels=[r"\alpha", r"\beta", r"\eta"])

g.triangle_plot([samples_sim_gd, samples_jk_gd, samples_th_gd],
                filled=True,
                legend_labels=[r'Simulation MCMC', r'Jackknife MCMC', r'Semi-analytical MCMC'],
                legend_loc='upper right',
                line_args=[
                    {'color': 'C4'},
                    {'color': 'C3'},
                    {'color': 'C5'}
                ],
                contour_colors=['C4', 'C3', 'C5'])

plt.savefig("figures/chap4/contours_emcee_"+version+".pdf")
plt.show()

# %%
#plot of the xi_sys
plt.figure(figsize=(15, 8))

samples = [samples_sim_emcee, samples_jk_emcee, samples_th_emcee]
colors = ['C4', 'C3', 'C5']
labels = ['Simulation MCMC', 'Jackknife MCMC', 'Semi-analytical MCMC']

for sample, color, label in zip(samples, colors, labels):
    quant = 0.84
    quantiles = [1 - quant, quant]
    nbins = psf_fitter.rho_stat_handler._treecorr_config['nbins']
    xi_psf_sys_samples = np.array([]).reshape(0, nbins)
    for i in range(len(sample)):
        xi_psf_sys = psf_fitter.compute_xi_psf_sys(sample[i])
        xi_psf_sys_samples = np.vstack((xi_psf_sys_samples, xi_psf_sys))

    xi_psf_sys_mean = np.mean(xi_psf_sys_samples, axis=0)
    xi_psf_sys_quant = np.quantile(xi_psf_sys_samples, quantiles, axis=0)
    theta = psf_fitter.rho_stat_handler.rho_stats['theta']
    plt.plot(theta, xi_psf_sys_mean, c=color, label=label)
    plt.plot(theta, xi_psf_sys_quant[0], c=color, ls='--')
    plt.plot(theta, xi_psf_sys_quant[1], c=color, ls='--')
    plt.fill_between(theta, xi_psf_sys_quant[0], xi_psf_sys_quant[1], color=color, alpha=0.1)

if os.path.exists(base_dir + '/xi_plus_' + version + '.fits'):
    xi_plus = fits.getdata(base_dir + '/xi_plus_' + version + '.fits')
    plt.plot(xi_plus['ANG'], xi_plus['VALUE'], c='k', ls='-.', label=r"$\xi^{\gamma \gamma}_+(\vartheta)$")
else:
    raise ValueError("xi_plus file not found")

plt.xscale('log')
plt.yscale('log')
plt.xlabel(r'$\vartheta$ (arcmin)', fontsize=16)
plt.ylabel(r'$\xi_{+}(\vartheta)$', fontsize=16)
plt.legend()
plt.title("Systematic error at 68\% level", fontsize=16)
plt.xticks(fontsize=16)
plt.yticks(fontsize=16)

plt.savefig("figures/chap4/xi_sys_emcee_" + version + ".pdf", bbox_inches='tight')
plt.show()


# %%
g = plots.get_subplot_plotter()

g.settings.figure_legend_frame = False
g.settings.alpha_filled_add=0.4

samples_lq_gd = MCSamples(samples=samples_sim_lq, names=[r"\alpha", r"\beta", r"\eta"], labels=[r"\alpha", r"\beta", r"\eta"])
samples_emcee_gd = MCSamples(samples=samples_sim_emcee, names=[r"\alpha", r"\beta", r"\eta"], labels=[r"\alpha", r"\beta", r"\eta"])

g.triangle_plot([samples_lq_gd, samples_emcee_gd],
                filled=True,
                legend_labels=[r'Simulation LS', r'Simulation MCMC'],
                legend_loc='upper right',
                line_args=[
                    {'color': 'black'},
                    {'color': 'brown'}
                ],
                contour_colors=['black', 'brown'])

plt.savefig("figures/chap4/lq_vs_emcee_"+version+".pdf")
plt.show()

# %%
plt.figure(figsize=(10, 8))

samples = [samples_sim_lq, samples_sim_emcee]
colors = ['black', 'brown']
labels = ['Simulation LS', 'Simulation MCMC']

for sample, color, label in zip(samples, colors, labels):
    quant = 0.84
    quantiles = [1-quant, quant]
    nbins = psf_fitter.rho_stat_handler._treecorr_config['nbins']
    xi_psf_sys_samples = np.array([]).reshape(0, nbins)
    for i in range(len(sample)):
        xi_psf_sys = psf_fitter.compute_xi_psf_sys(sample[i])
        xi_psf_sys_samples = np.vstack((xi_psf_sys_samples, xi_psf_sys))
    
    xi_psf_sys_mean = np.mean(xi_psf_sys_samples, axis=0)
    xi_psf_sys_quant = np.quantile(xi_psf_sys_samples, quantiles, axis=0)
    theta = psf_fitter.rho_stat_handler.rho_stats['theta']
    plt.plot(theta, xi_psf_sys_mean, c=color, label=label)
    plt.plot(theta, xi_psf_sys_quant[0], c=color, ls='--')
    plt.plot(theta, xi_psf_sys_quant[1], c=color, ls='--')
    plt.fill_between(theta, xi_psf_sys_quant[0], xi_psf_sys_quant[1], color=color, alpha=0.1)

plt.xscale('log')
plt.yscale('log')
plt.xlabel(r'$\vartheta$ (arcmin)', fontsize=20)
plt.ylabel(r'$\xi_{\rm PSF, sys}(\vartheta)$', fontsize=20)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.legend(fontsize=24)
#plt.title("Systematic error at 68\% level", fontsize=24)

plt.savefig("figures/chap4/xi_sys_lq_vs_emcee_"+version+".pdf", bbox_inches='tight')
plt.show()
# %%
