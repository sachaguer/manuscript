"""
Plot observation for the BBKS cosmological toy model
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
import matplotlib.cm as cm
from matplotlib.colors import LogNorm, SymLogNorm
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from mpl_toolkits.axes_grid1 import make_axes_locatable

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

    snakemake = snakemake_interactive("plot_observation_bbks_toy_model", workdir="../")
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
# Load the data
data = np.load(snakemake.input.data)
delta = np.load(snakemake.input.groundtruth)
noise = np.load(snakemake.input.noise)
mask = np.load(snakemake.input.mask)

data_v = np.ma.masked_array(data, mask=mask)
noise_v = np.ma.masked_array(noise, mask=mask)

# visualize the data field
cmap_data = sns.cubehelix_palette(start=.5, rot=-.5, as_cmap=True, reverse=True)
cmap_data.set_bad("C7")  # Set the masked (bad) color to grey

# %%
fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(18, 6))

# visualize the delta field
im0 = ax0.imshow(
    delta,
    vmin=-max(-delta.min(), delta.max()),
    vmax=max(-delta.min(), delta.max()),
    origin="lower",
    cmap=cmap_data,
)
ax0.set_title("Groundtruth $\\delta$")
divider = make_axes_locatable(ax0)
cax0 = divider.append_axes("right", size="5%", pad=0.1)
cbar0 = fig.colorbar(im0, cax=cax0)

# visualize the noise field
vmin, vmax = np.min(noise_v), np.max(noise_v)
linthresh = 1e-5
linscale = 1.0
norm = SymLogNorm(
    linthresh=linthresh,
    linscale=linscale,
    vmin=-max(-vmin, vmax),
    vmax=max(-vmin, vmax),
    base=10,
)
cmap = plt.get_cmap("PiYG")
cmap.set_bad("C7")
im1 = ax1.imshow(noise_v, cmap=cmap, norm=norm, origin="lower")
ax1.set_title("Noise")
divider = make_axes_locatable(ax1)
cax1 = divider.append_axes("right", size="5%", pad=0.1)
cbar1 = fig.colorbar(im1, cax=cax1)

# visualize the data field
im2 = ax2.imshow(
    data_v,
    vmin=-max(-data_v.min(), data_v.max()),
    vmax=max(-data_v.min(), data_v.max()),
    origin="lower",
    cmap=cmap_data,
)
ax2.set_title("Data")
divider = make_axes_locatable(ax2)
cax2 = divider.append_axes("right", size="5%", pad=0.1)
cbar2 = fig.colorbar(im2, cax=cax2)

plt.savefig(snakemake.output[0], bbox_inches="tight")
plt.show()
# %%
