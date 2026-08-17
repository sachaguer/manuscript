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

    snakemake = snakemake_interactive("gaussian_vs_non_gaussian", workdir="../")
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
rng = np.random.default_rng(seed=42)

# Generate a random field with a power-law spectrum P(k) ~ k^-alpha
N = 256 # grid size = N x N
alpha = 2 # spectral slope

kx = np.fft.fftfreq(N) * N
ky = np.fft.fftfreq(N) * N
KX, KY = np.meshgrid(kx, ky, indexing="ij")
K = np.sqrt(KX**2 + KY**2)
K[0, 0] = 1.0 # avoid division by zero at the DC mode

Pk = K ** (-alpha)
Pk[0, 0] = 0.0 # zero mean

white = rng.normal(size=(N, N))
white_ft = np.fft.fft2(white)
gauss_ft = white_ft * np.sqrt(Pk)
gauss_field = np.real(np.fft.ifft2(gauss_ft))
gauss_field = (gauss_field - gauss_field.mean()) / gauss_field.std()

target_amplitude = np.abs(np.fft.fft2(gauss_field))

# Build a non-Gaussian field using a lognormal transformation of the Gaussian field
lognormal_seed = np.exp(1.02 * gauss_field)
lognormal_seed = (lognormal_seed - lognormal_seed.mean()) / lognormal_seed.std()
target_values_sorted = np.sort(lognormal_seed.ravel())

# Enforce target amplitude
def iaaft(target_amp, target_sorted_vals, n_iter=200, seed=0):
    rng_local = np.random.default_rng(seed)
    N_ = target_amp.shape[0]
    field = rng_local.permutation(target_sorted_vals).reshape(N_, N_)
    for _ in range(n_iter):
        ft = np.fft.fft2(field)
        phases = np.angle(ft)
        ft_new = target_amp * np.exp(1j * phases)
        field = np.real(np.fft.ifft2(ft_new))
        ranks = np.argsort(np.argsort(field.ravel()))
        field = target_sorted_vals[ranks].reshape(N_, N_)
    return field

nongauss_field = iaaft(target_amplitude, target_values_sorted, n_iter=300, seed=1)
nongauss_field = (nongauss_field - nongauss_field.mean()) / nongauss_field.std()

# %%
# Plot the figures
vmin = min(gauss_field.min(), nongauss_field.min())
vmax = max(gauss_field.max(), nongauss_field.max())

plt.figure()

plt.imshow(gauss_field, cmap="RdBu_r", vmin=vmin, vmax=vmax)
plt.xticks([])
plt.yticks([])
plt.title("Gaussian random field\n  ")
plt.colorbar()

plt.savefig(snakemake.output[0], bbox_inches="tight", dpi=300)
plt.show()

plt.figure()

plt.imshow(nongauss_field, cmap="RdBu_r", vmin=vmin, vmax=vmax)
plt.xticks([])
plt.yticks([])
plt.title("Non-Gaussian random field\n (same power spectra)")
plt.colorbar()

plt.savefig(snakemake.output[1], bbox_inches="tight", dpi=300)
plt.show()
# %%
