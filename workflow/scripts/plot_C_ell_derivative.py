"""
Script to make a plot of angular power spectrum derivative w.r.t cosmological parameters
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
import jax
import jax.numpy as jnp
import jax_cosmo as jc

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

    snakemake = snakemake_interactive("c_ell_derivative", workdir="../")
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
# Get cosmological parameters from config
Omega_m, Omega_b, h, sigma_8, n_s, w = utils.get_cosmo_parameters(config)
Omega_c = Omega_m - Omega_b

# %%
def get_cosmology(Omega_m, Omega_b, h, sigma_8, n_s, w):
    return jc.Cosmology(
        Omega_c=Omega_m - Omega_b,
        Omega_b=Omega_b,
        h=h,
        sigma8=sigma_8,
        n_s=n_s,
        w0=w, Omega_k=0.0, wa=0.0
    )

# %%
# Define a redshift distribution
nz = jc.redshift.smail_nz(1., 2., 1.0)

# %%
ell = jnp.logspace(1, np.log10(2000), 100)

@jax.jit
def get_c_ell(p):
    Omega_m, Omega_b, h, sigma_8, n_s, w = p[0], p[1], p[2], p[3], p[4], p[5]
    cosmo = get_cosmology(Omega_m, Omega_b, h, sigma_8, n_s, w)
    
    # Create a probe
    probe = jc.probes.WeakLensing([nz], sigma_e=0.26)
    c_ell = jc.angular_cl.angular_cl(cosmo, ell, [probe])
    return c_ell[0]


# %%
cosmo_params = jnp.array([Omega_m, Omega_b, h, sigma_8, n_s, w])
cell_fiducial = get_c_ell(cosmo_params)


# %%
# Compute derivatives w.r.t cosmological parameters
deriv_func = jax.jit(jax.jacfwd(get_c_ell))
derivatives = deriv_func(cosmo_params)

# %%
fig, ax = plt.subplots()

mask = ell > 250
for i, param_name in enumerate([r"$\Omega_m$", r"$\Omega_b$", r"$h$", r"$\sigma_8$", r"$n_s$", r"$w$"]):
    ax.plot(ell[mask], derivatives[mask, i], label=param_name)

# Force a draw so the offset text is created, then read it
fig.canvas.draw()
text_offset_axis = ax.yaxis.get_offset_text().get_text()
ax.yaxis.get_offset_text().set_visible(False)

ax.set_xlabel(r"$\ell$")
ax.set_ylabel(r"$\frac{\partial C_\ell}{\partial \theta_i}$" + f" {text_offset_axis}")
ax.legend()

fig.savefig(snakemake.output[0])
plt.show()


# %%
