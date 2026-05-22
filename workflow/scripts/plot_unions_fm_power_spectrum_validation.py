"""
Script to plot the validation for the angular power spectrum of the UNIONS forward model.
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

    snakemake = snakemake_interactive("unions_fm_power_spectrum_validation", workdir="../")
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
# Load the simulated and the theory power spectrum
sim_cls = np.load("data/UNIONS_forward_model/gowerstreet_unions_like_cell.npy")
theory_cls = np.load("data/UNIONS_forward_model/theory_unions_like_cell.npy")

# %%
ratio_cls = sim_cls / theory_cls

mean_ratio = np.mean(ratio_cls, axis=0)
std_ratio = np.std(ratio_cls, axis=0)


# %%
plt.figure()

plt.plot(mean_ratio)

""" plt.fill_between(
    np.arange(len(mean_ratio)),
    mean_ratio - std_ratio,
    mean_ratio + std_ratio,
    alpha=0.3,
    label=r"$\pm 1 \, \sigma$ uncertainty"
) """

plt.axhline(1, c='k', ls='--')

plt.axhspan(0.98, 1.02, color='gray', alpha=0.2, label=r"$\pm 2\%$ region")
plt.axhline(0.98, c='gray', ls='--')
plt.axhline(1.02, c='gray', ls='--')

plt.xlabel(r"$\ell$")
plt.ylabel(r"$C_\ell^\mathrm{sim} / C_\ell^\mathrm{theory}$")

plt.xscale("log")
plt.xlim(10, 1000)
y_bottom, y_top = plt.ylim()
plt.ylim(max(0.95, y_bottom), min(1.10, y_top))
plt.legend()

plt.savefig(snakemake.output[0])
plt.show()

# %%
