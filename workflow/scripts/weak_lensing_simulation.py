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
import matplotlib.patches as patches
import matplotlib.animation as animation
from astropy.modeling.models import Sersic2D
from astropy.visualization import simple_norm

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

    snakemake = snakemake_interactive("weak_lensing_simulation", workdir="../")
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
# Configuration 
N_GALAXIES = 400
SEED = 144
np.random.seed(SEED)

# %%
# Generate random galaxy field
# Uniform positioning in a circle 200x200 box
galaxy_x_pos = np.random.uniform(-100, 100, N_GALAXIES)
galaxy_y_pos = np.random.uniform(-100, 100, N_GALAXIES)

# Random orientations
fixed_major_axis = 5.0
position_angle = np.random.uniform(0, 2*np.pi, N_GALAXIES)

sigma_e = 0.26
e_1 = np.random.normal(0, sigma_e, N_GALAXIES)
e_2 = np.random.normal(0, sigma_e, N_GALAXIES)
chi = np.hypot(e_1, e_2)
chi = np.clip(chi, 0, 0.999)

major_axes = np.full(N_GALAXIES, fixed_major_axis)
q_s = ( 1 - chi) / (1 + chi)
minor_axes = major_axes * q_s

# %%

# %%
fig, ax = plt.subplots()

for i in range(N_GALAXIES):
    ellipse = patches.Ellipse(
        (galaxy_x_pos[i], galaxy_y_pos[i]),
        width=major_axes[i],
        height=minor_axes[i],
        angle=np.degrees(position_angle[i]),
        edgecolor='white',
        facecolor='none',
        linewidth=1.5,
        alpha=0.6
    )
    ax.add_patch(ellipse)
ax.set_xlim(-110, 110)
ax.set_ylim(-110, 110)

ax.set_aspect('equal')
ax.axis('off')
ax.set_facecolor('black')
fig.set_facecolor('black')
plt.savefig("figures/defence/unlensed_simulation.png", dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.show()


# %%
# Add lensing using a Singular Isothermal Sphere at the origin
theta_E = 40.0  # Einstein radius
r_min = 3.0 # Softening radius to avoid singularity

def sis_kappa_gamma(
    x,
    y,
    theta_E=theta_E,
    r_min=r_min
):
    r = np.hypot(x, y)
    r_eff = np.maximum(r, r_min)
    kappa = theta_E / (2 * r_eff)
    gamma_mag = theta_E / (2 * r_eff)

    # Tangential shear components
    phi = np.arctan2(y, x)
    gamma_pa = phi + np.pi/2
    gamma_1 = gamma_mag * np.cos(2 * gamma_pa)
    gamma_2 = gamma_mag * np.sin(2 * gamma_pa)
    return kappa, gamma_1, gamma_2

# Converters ellipticity to position angle
def axis_ratio_pa_to_complex_e(q, pa):
    chi = (1 - q) / (1 + q)
    return chi * np.exp(2j * pa)

def complex_e_to_axis_ratio_pa(e):
    chi = np.abs(e)
    chi = np.clip(chi, 0, 0.999)  # Avoid division by zero
    q = (1 - chi) / (1 + chi)
    pa = 0.5 * np.angle(e)
    return q, pa

# %%
# Apply the lensing distortions to every galaxy in the field
q_s = minor_axes / major_axes
e_s = axis_ratio_pa_to_complex_e(q_s, position_angle)

kappa, gamma_1, gamma_2 = sis_kappa_gamma(galaxy_x_pos, galaxy_y_pos)
gamma = gamma_1 + 1j * gamma_2
g = gamma / (1) # reduced shear

e_obs = (e_s + g) / (1 + np.conj(g) * e_s)
q_obs, pa_obs = complex_e_to_axis_ratio_pa(e_obs)

# Add magnification
mu = 1.0 / ((1 - kappa)**2 - np.abs(gamma)**2)
mu = np.clip(mu, 0, 3)

size_scale = np.sqrt(np.abs(mu))
major_axes_obs = major_axes * size_scale
minor_axes_obs = minor_axes * size_scale


# %%
# Do the plot
fig, ax = plt.subplots()

for i in range(N_GALAXIES):
    ellipse = patches.Ellipse(
        (galaxy_x_pos[i], galaxy_y_pos[i]),
        width=major_axes_obs[i],
        height=minor_axes_obs[i],
        angle=np.degrees(pa_obs[i]),
        edgecolor='white',
        facecolor='none',
        linewidth=1.5,
        alpha=0.6
    )
    ax.add_patch(ellipse)

# mark the lens
ax.scatter([0], [0], color='yellow', marker='*', s=200, zorder=5)

ax.set_xlim(-110, 110)
ax.set_ylim(-110, 110)
ax.set_aspect('equal')
ax.axis('off')
ax.set_facecolor('black')
fig.set_facecolor('black')
plt.savefig("figures/defence/lensed_simulation.png", dpi=300, bbox_inches='tight', facecolor=fig.get_facecolor())
plt.show()

# %%
# Build an animation for the correlation function

# Estimate the pair seprations and correlation contributions
N = N_GALAXIES
x, y = galaxy_x_pos, galaxy_y_pos
E = e_obs

# Pairwise separation vectors
dx = x[:, None] - x[None, :]
dy = y[:, None] - y[None, :]
r = np.hypot(dx, dy)
phi = np.arctan2(dy, dx)

# Rotate each galaxy in the frame of the pair sepration
rot = np.exp(-2j * phi)
E_i_rot = E[:, None] * rot
E_j_rot = E[None, :] * rot

er_i, ex_i = -E_i_rot.real, -E_i_rot.imag
er_j, ex_j = -E_j_rot.real, -E_j_rot.imag

xi_contrib = er_i * er_j + ex_i * ex_j # per-pair contribution to xi_+

# Only keep upper triangle
iu, ju = np.triu_indices(N, k=1)
pair_r = r[iu, ju]
pair_xi = xi_contrib[iu, ju]

# Shuffle pair order so the animation "samples" pairs randomly, not by index
order = np.random.permutation(len(pair_r))
pair_r = pair_r[order]
pair_xi = pair_xi[order]
pair_i = iu[order]
pair_j = ju[order]


# %%
# Choose a binning 
n_bins = 20
bin_edges = np.logspace(np.log10(1), np.log10(200), n_bins + 1)
bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])

sum_xi = np.zeros(n_bins)
count = np.zeros(n_bins)

# Make the plot
BATCH_SIZE = 150   # pairs revealed per frame
n_frames = int(np.ceil(len(pair_r) / BATCH_SIZE))

fig, (ax_field, ax_corr) = plt.subplots(1, 2, figsize=(14, 6))
fig.set_facecolor('black')

# --- static field of galaxies (drawn once) ---
ax_field.set_facecolor('black')
for i in range(N):
    ellipse = patches.Ellipse(
        (x[i], y[i]), width=major_axes_obs[i], height=minor_axes_obs[i],
        angle=np.degrees(pa_obs[i]), edgecolor='white', facecolor='none',
        linewidth=1.2, alpha=0.5
    )
    ax_field.add_patch(ellipse)
ax_field.scatter([0], [0], color='yellow', marker='*', s=150, zorder=5)
ax_field.set_xlim(-110, 110); ax_field.set_ylim(-110, 110)
ax_field.set_aspect('equal'); ax_field.axis('off')

pair_lines = []  # line artists for the current batch, cleared each frame

# --- correlation panel ---
ax_corr.set_facecolor('black')
bars = ax_corr.bar(bin_centers, np.zeros(n_bins),
                    width=np.diff(bin_edges), align='center',
                    color='#3cbc78', edgecolor='white', alpha=0.8)
ax_corr.set_xscale('log')
ax_corr.set_xlim(bin_edges[0], bin_edges[-1])
ax_corr.set_ylim(-0.10, 0.50)  # tune to your data's range
ax_corr.set_xlabel(r'Separation $\theta$', color='white')
ax_corr.set_ylabel(r'$\xi_+(\theta)$', color='white')
ax_corr.tick_params(colors='white')
for spine in ax_corr.spines.values():
    spine.set_color('white')

pair_counter_text = ax_corr.text(
    0.02, 0.95, '', transform=ax_corr.transAxes,
    color='white', fontsize=12, va='top'
)

def update(frame):
    global pair_lines
    # remove previous batch's connecting lines
    for ln in pair_lines:
        ln.remove()
    pair_lines = []

    start = frame * BATCH_SIZE
    end = min(start + BATCH_SIZE, len(pair_r))

    for k in range(start, end):
        i, j = pair_i[k], pair_j[k]
        ln, = ax_field.plot([x[i], x[j]], [y[i], y[j]],
                             color='#f4a636', linewidth=0.6, alpha=0.5)
        pair_lines.append(ln)

        b = np.searchsorted(bin_edges, pair_r[k]) - 1
        if 0 <= b < n_bins:
            sum_xi[b] += pair_xi[k]
            count[b] += 1

    xi_est = np.divide(sum_xi, count, out=np.zeros_like(sum_xi), where=count > 0)
    for bar, h in zip(bars, xi_est):
        bar.set_height(h)

    pair_counter_text.set_text(f'Pairs counted: {end} / {len(pair_r)}')
    return list(bars) + pair_lines + [pair_counter_text]

ani = animation.FuncAnimation(fig, update, frames=n_frames, interval=80, blit=False)
ani.save('figures/defence/correlation_function_buildup.gif', writer='pillow', fps=12)

# %%
# Do the tangential shear instead
N = N_GALAXIES
x, y = galaxy_x_pos, galaxy_y_pos
E = e_obs

r_from_lens = np.hypot(x, y)
phi_from_lens = np.arctan2(y, x)

# Rotate each galaxy's ellipticity into the tangential/cross frame relative to the lens
rot = np.exp(-2j * phi_from_lens)
e_rot = E * rot
e_t = -e_rot.real   # tangential component
e_x = -e_rot.imag   # cross component (should average to ~0: a good sanity check)

order = np.random.permutation(N)
r_shuf, et_shuf, ex_shuf = r_from_lens[order], e_t[order], e_x[order]

# %%
n_bins = 20
bin_edges = np.logspace(np.log10(theta_E), np.log10(150), n_bins + 1)
bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])
sum_et, count = np.zeros(n_bins), np.zeros(n_bins)

BATCH_SIZE = 2  # pairs revealed per frame
n_frames = int(np.ceil(N / BATCH_SIZE))

fig, (ax_field, ax_corr) = plt.subplots(1, 2, figsize=(14, 6))
fig.set_facecolor('black')

# --- static field of galaxies (drawn once) ---
ax_field.set_facecolor('black')
for i in range(N):
    ellipse = patches.Ellipse(
        (x[i], y[i]), width=major_axes_obs[i], height=minor_axes_obs[i],
        angle=np.degrees(pa_obs[i]), edgecolor='white', facecolor='none',
        linewidth=1.2, alpha=0.5
    )
    ax_field.add_patch(ellipse)
ax_field.scatter([0], [0], color='yellow', marker='*', s=150, zorder=5)
ax_field.set_xlim(-110, 110); ax_field.set_ylim(-110, 110)
ax_field.set_aspect('equal'); ax_field.axis('off')

# --- correlation panel ---
ax_corr.set_facecolor('black')
bars = ax_corr.bar(bin_centers, np.zeros(n_bins),
                    width=np.diff(bin_edges), align='center',
                    color='#3cbc78', edgecolor='white', alpha=0.8)
theta_curve = np.logspace(np.log10(bin_edges[0]), np.log10(bin_edges[-1]), 200)
gamma_t_theory = theta_E/ (2 * np.maximum(theta_curve, r_min))
ax_corr.plot(theta_curve, gamma_t_theory, color='#f4a636', linewidth=2, label=r'SIS prediction: $\gamma_t=\theta_E/2 \theta$')
ax_corr.legend(facecolor='black', labelcolor='white')
ax_corr.set_xscale('log')
ax_corr.set_xlim(bin_edges[0], bin_edges[-1])
ax_corr.set_ylim(-0.10, 1.0)  # tune to your data's range
ax_corr.set_xlabel(r'Separation $\theta$', color='white')
ax_corr.set_ylabel(r'$\gamma_t(\theta)$', color='white')
ax_corr.tick_params(colors='white')
for spine in ax_corr.spines.values():
    spine.set_color('white')

pair_counter_text = ax_corr.text(
    0.02, 1.05, '', transform=ax_corr.transAxes,
    color='white', fontsize=12, va='top'
)

pair_lines = []  # line artists for the current batch, cleared each frame

def update(frame):
    global pair_lines
    # remove previous batch's connecting lines
    for ln in pair_lines:
        ln.remove()
    pair_lines = []

    start = frame * BATCH_SIZE
    end = min(start + BATCH_SIZE, N)

    for k in range(start, end):
        ln, = ax_field.plot([x[k], 0], [y[k], 0],
                                color='#f4a636', linewidth=0.6, alpha=0.5)
        pair_lines.append(ln)

        b = np.searchsorted(bin_edges, r_shuf[k]) - 1
        if 0 <= b < n_bins:
            sum_et[b] += et_shuf[k]
            count[b] += 1
    et_est = np.divide(sum_et, count, out=np.zeros_like(sum_et), where=count > 0)

    for bar, h in zip(bars, et_est):
        bar.set_height(h)

    pair_counter_text.set_text(f'Pairs counted: {end} / {N_GALAXIES}')
    return list(bars) + pair_lines + [pair_counter_text]

ani = animation.FuncAnimation(fig, update, frames=n_frames, interval=80, blit=False)
ani.save('figures/defence/tangential_shear_function_buildup.gif', writer='pillow', fps=12)

# %%
# Try to build a glass mock
import healpy as hp

import camb
import pyccl as ccl
from cosmology.compat.camb import Cosmology

import glass
import glass.ext.camb

import cs_util.cosmo as cosmo_th

# %%

# creating a numpy random number generator for sampling
rng = np.random.default_rng(seed=42)

# cosmology for the simulation
cosmo_cs = cosmo_th.get_cosmo()

# basic parameters of the simulation
nside = lmax = 512

# set up CAMB parameters for matter angular power spectrum
pars = camb.set_params(
    H0=100 * cosmo_cs["h"],
    omch2=cosmo_cs["Omega_c"] * cosmo_cs["h"]**2,
    ombh2=cosmo_cs["Omega_b"] * cosmo_cs["h"]**2,
    NonLinear=camb.model.NonLinear_both,
)
results = camb.get_background(pars)

# get the cosmology from CAMB
cosmo = Cosmology(results)

# shells of 200 Mpc in comoving distance spacing
zb = glass.distance_grid(cosmo, 0.0, 1.0, dx=200.0)

# linear radial window functions
shells = glass.linear_windows(zb)

# compute the angular matter power spectra of the shells with CAMB
cls = glass.ext.camb.matter_cls(pars, lmax, shells)

# apply discretisation to the full set of spectra:
# - HEALPix pixel window function (`nside=nside`)
# - maximum angular mode number (`lmax=lmax`)
# - number of correlated shells (`ncorr=3`)
cls = glass.discretized_cls(cls, nside=nside, lmax=lmax, ncorr=3)

# %%
# set up lognormal fields for simulation
fields = glass.lognormal_fields(shells)

# compute Gaussian spectra for lognormal fields from discretised spectra
gls = glass.solve_gaussian_spectra(fields, cls)

# generator for lognormal matter fields
matter = glass.generate(fields, gls, nside, ncorr=3, rng=rng)

# this will compute the convergence field iteratively
convergence = glass.MultiPlaneConvergence(cosmo)

# localised redshift distribution
# the actual density per arcmin2 does not matter here, it is never used
z = np.linspace(0.0, 1.0, 101)
dndz = np.exp(-((z - 0.5) ** 2) / (0.1) ** 2)

# distribute dN/dz over the radial window functions
ngal = glass.partition(z, dndz, shells)

# %%
plt.figure()
plt.plot(z, dndz)
plt.show()
# %%
# the integrated convergence and shear field over the redshift distribution
kappa_bar = np.zeros(12 * nside**2)
gamm1_bar = np.zeros(12 * nside**2)
gamm2_bar = np.zeros(12 * nside**2)

# main loop to simulate the matter fields iterative
for i, delta_i in enumerate(matter):
    # add lensing plane from the window function of this shell
    convergence.add_window(delta_i, shells[i])

    # get convergence field
    kappa_i = convergence.kappa

    # compute shear field
    gamm1_i, gamm2_i = glass.shear_from_convergence(kappa_i)

    # add to mean fields using the galaxy number density as weight
    kappa_bar += ngal[i] * kappa_i
    gamm1_bar += ngal[i] * gamm1_i
    gamm2_bar += ngal[i] * gamm2_i

# normalise mean fields by the total galaxy number density
kappa_bar /= ngal.sum()
gamm1_bar /= ngal.sum()
gamm2_bar /= ngal.sum()

# %%
# get the expected cls from CAMB
pars.min_l = 1
pars.set_for_lmax(lmax)
pars.SourceWindows = [
    camb.sources.SplinedSourceWindow(z=z, W=dndz, source_type="lensing"),
]
theory_cls = camb.get_results(pars).get_source_cls_dict(lmax=lmax, raw_cl=True)

# get the HEALPix pixel window function, since the lensing fields have it
pw = hp.pixwin(nside, lmax=lmax)

ell = np.arange(lmax + 1)
theory = theory_cls["W1xW1"] * pw**2

theta = np.logspace(0, 2, 100)

xip, xim = cosmo_th.c_ell_to_xi(cosmo_cs, theta, ell, theory)

# %%
plt.figure()

plt.plot(theta, xip, label=r"$\xi_+$")

plt.xscale("log")
plt.yscale("log")

plt.show()

# %%
# Pick a patch center on the sphere 
rng2 = np.random.default_rng(seed=123)
lon0 = rng2.uniform(0, 360)
lat0 = rng2.uniform(-30, 30)

FOV_DEG = 5
N_GALAXIES = 1_000

# Random galaxy positions in local coords
half_fov_arcmin = FOV_DEG * 60 / 2
gx_arcmin = rng2.uniform(-half_fov_arcmin, half_fov_arcmin, N_GALAXIES)
gy_arcmin = rng2.uniform(-half_fov_arcmin, half_fov_arcmin, N_GALAXIES)

# Gnomonic projection
def tangent_plane_to_lonlat(x_arcmin, y_arcmin, lon0_deg, lat0_deg):
    x = np.radians(x_arcmin / 60)
    y = np.radians(y_arcmin / 60)
    lat0 = np.radians(lat0_deg)

    rho = np.hypot(x, y)
    c = np.arctan(rho)
    sinc, cosc = np.sin(c), np.cos(c)

    lat = np.where(rho > 1e-12,
                    np.arcsin(cosc * np.sin(lat0) + (y * sinc * np.cos(lat0)) / np.where(rho==0,1,rho)),
                    lat0)
    lon = np.radians(lon0_deg) + np.arctan2(
        x * sinc,
        rho * np.cos(lat0) * cosc - y * np.sin(lat0) * sinc
    )
    return np.degrees(lon) % 360, np.degrees(lat)

gal_lon, gal_lat = tangent_plane_to_lonlat(gx_arcmin, gy_arcmin, lon0, lat0)

# %%
# ---------------------------------------------------------------
# 4. Sample the HEALPix maps directly at galaxy positions (bilinear)
# ---------------------------------------------------------------
kappa_g = hp.get_interp_val(kappa_bar, gal_lon, gal_lat, lonlat=True)
gamma1_g = hp.get_interp_val(gamm1_bar, gal_lon, gal_lat, lonlat=True)
gamma2_g = hp.get_interp_val(gamm2_bar, gal_lon, gal_lat, lonlat=True)

gamma_g = gamma1_g + 1j * gamma2_g
g_reduced = gamma_g / (1 - kappa_g)

print("kappa range in patch:", kappa_g.min(), kappa_g.max())
print("gamma magnitude range:", np.abs(gamma_g).min(), np.abs(gamma_g).max())

# %%
sigma_e = 0.001
e1_i = np.random.normal(0, sigma_e, N_GALAXIES)
e2_i = np.random.normal(0, sigma_e, N_GALAXIES)
chi = np.clip(np.hypot(e1_i, e2_i), 0, 0.999)
position_angle = np.random.uniform(0, 2*np.pi, N_GALAXIES)

fixed_major_axis = 0.5
major_axes = np.full(N_GALAXIES, fixed_major_axis)
q_s = (1 - chi) / (1 + chi)
minor_axes = major_axes * q_s

e_s = axis_ratio_pa_to_complex_e(q_s, position_angle)
e_obs = (e_s + g_reduced) / (1 + np.conj(g_reduced) * e_s)
q_obs, pa_obs = complex_e_to_axis_ratio_pa(e_obs)

mu = 1.0 / ((1 - kappa_g)**2 - np.abs(gamma_g)**2)
mu = np.clip(mu, 0.5, 2.0)
major_axes_obs = major_axes * np.sqrt(np.abs(mu))
minor_axes_obs = major_axes_obs * q_obs

# Use gx_arcmin, gy_arcmin as your flat-sky galaxy positions (in arcmin)
# for both plotting the field and for the xi_+ pair-correlation code from before.


# %%
N = N_GALAXIES
x, y = gx_arcmin, gy_arcmin
E = e_obs

# Pairwise separation vectors
dx = x[:, None] - x[None, :]
dy = y[:, None] - y[None, :]
r = np.hypot(dx, dy)
phi = np.arctan2(dy, dx)

# Rotate each galaxy in the frame of the pair sepration
rot = np.exp(-2j * phi)
E_i_rot = E[:, None] * rot
E_j_rot = E[None, :] * rot

er_i, ex_i = -E_i_rot.real, -E_i_rot.imag
er_j, ex_j = -E_j_rot.real, -E_j_rot.imag

xi_contrib = er_i * er_j + ex_i * ex_j # per-pair contribution to xi_+

# Only keep upper triangle
iu, ju = np.triu_indices(N, k=1)
pair_r = r[iu, ju]
pair_xi = xi_contrib[iu, ju]

# Shuffle pair order so the animation "samples" pairs randomly, not by index
order = np.random.permutation(len(pair_r))
pair_r = pair_r[order]
pair_xi = pair_xi[order]
pair_i = iu[order]
pair_j = ju[order]


# %%
# Choose a binning 
n_bins = 20
bin_edges = np.logspace(np.log10(1), np.log10(200), n_bins + 1)
bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])

sum_xi = np.zeros(n_bins)
count = np.zeros(n_bins)

# Make the plot
BATCH_SIZE = 400   # pairs revealed per frame
n_frames = int(np.ceil(len(pair_r[:140_000]) / BATCH_SIZE))

print(f"Total pairs: {len(pair_r)}, BATCH_SIZE: {BATCH_SIZE}, n_frames: {n_frames}")

fig, (ax_field, ax_corr) = plt.subplots(1, 2, figsize=(14, 6))
fig.set_facecolor('black')

# --- static field of galaxies (drawn once) ---
ax_field.set_facecolor('black')
for i in range(N):
    ellipse = patches.Ellipse(
        (x[i], y[i]), width=major_axes_obs[i], height=minor_axes_obs[i],
        angle=np.degrees(pa_obs[i]), edgecolor='white', facecolor='none',
        linewidth=1.2, alpha=0.5
    )
    ax_field.add_patch(ellipse)
reso_arcmin = FOV_DEG * 60 / 200  # 200x200 pixel image
kappa_patch = hp.gnomview(kappa_bar, rot=(lon0, lat0, 0), xsize=200,
                           reso=reso_arcmin, return_projected_map=True, no_plot=True)
plt.close()  # gnomview auto-opens a figure; close it, we'll use the array ourselves

ax_field.imshow(kappa_patch, origin='lower',
                extent=[-half_fov_arcmin, half_fov_arcmin, -half_fov_arcmin, half_fov_arcmin],
                cmap='inferno', alpha=0.6)
ax_field.set_aspect('equal'); ax_field.axis('off')

pair_lines = []  # line artists for the current batch, cleared each frame

# --- correlation panel ---
ax_corr.set_facecolor('black')

BAR_BASE = 1e-7

bars = ax_corr.bar(bin_centers, np.full(n_bins, BAR_BASE),
                    width=np.diff(bin_edges), align='center',
                    color='#3cbc78', edgecolor='white', alpha=0.8, bottom=BAR_BASE)
ax_corr.set_xscale('log')
ax_corr.set_yscale('symlog', linthresh=1e-7)

ax_corr.plot(
    theta, xip, color='#f4a636', linewidth=2, label=r'Theory $\xi_+(\theta)$'
)
ax_corr.set_xlim(bin_edges[0], bin_edges[-1])
ax_corr.set_xlabel(r'$\theta$ [arcmin]', color='white')
ax_corr.set_ylabel(r'$\xi_+(\theta)$', color='white')
ax_corr.tick_params(colors='white')
for spine in ax_corr.spines.values():
    spine.set_color('white')

pair_counter_text = ax_corr.text(
    0.02, 1.05, '', transform=ax_corr.transAxes,
    color='white', fontsize=12, va='top'
)

def update(frame):
    global pair_lines
    # remove previous batch's connecting lines
    for ln in pair_lines:
        ln.remove()
    pair_lines = []

    start = frame * BATCH_SIZE
    end = min(start + BATCH_SIZE, len(pair_r))

    for k in range(start, end):
        i, j = pair_i[k], pair_j[k]
        ln, = ax_field.plot([x[i], x[j]], [y[i], y[j]],
                             color='#f4a636', linewidth=0.6, alpha=0.5)
        pair_lines.append(ln)

        b = np.searchsorted(bin_edges, pair_r[k]) - 1
        if 0 <= b < n_bins:
            sum_xi[b] += pair_xi[k]
            count[b] += 1

    xi_est = np.divide(sum_xi, count, out=np.zeros_like(sum_xi), where=count > 0)
    for bar, h in zip(bars, xi_est):
        if h > 0:
            bar.set_y(BAR_BASE)
            bar.set_height(max(h - BAR_BASE, 1e-12))
        else:
            # negative or ~zero bin: shrink to baseline instead of going negative
            bar.set_y(BAR_BASE)
            bar.set_height(1e-12)

    pair_counter_text.set_text(f'Pairs counted: {end} / {len(pair_r)}')
    return list(bars) + pair_lines + [pair_counter_text]

ani = animation.FuncAnimation(fig, update, frames=n_frames, interval=80, blit=False)
ani.save('figures/defence/correlation_function_buildup.gif', writer='pillow', fps=12)


# %%
import treecorr

treecorr_config = {
    "sep_units": "arcmin",
    "min_sep": 1.0,
    "max_sep": 200.0,
    "nbins": 20,
    "bin_slop": 0.1,
}

cat_gal = treecorr.Catalog(
    ra=gal_lon, dec=gal_lat, g1=e_obs.real, g2=e_obs.imag, ra_units="deg", dec_units="deg"
)

gg = treecorr.GGCorrelation(**treecorr_config)
gg.process(cat_gal)
# %%
plt.figure()

plt.plot(theta, xip, label=r"$\xi_+$ theory", color='orange')
plt.errorbar(
    gg.meanr, gg.xip, yerr=np.sqrt(gg.varxip), label=r"$\xi_+$ treecorr", color='cyan', ls='--'
)

plt.xscale('log')
plt.yscale('log')
plt.show()
# %%
