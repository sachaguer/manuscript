"""
Script to plot the footprint of several WL surveys.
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
from astropy.io import fits
import healpy as hp
import matplotlib.patches as mpatches
import matplotlib.lines as mlines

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

    snakemake = snakemake_interactive("plot_wl_survey_footprint", workdir="../")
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
experiments = [
    "Euclid",
    "UNIONS",
    "DESY3",
    "KiDS-1000",
    "HSCY3"
]

masks = {}

# Load the configuration file for the weak lensing experiment
path_config = config["config_wl_experiment"]

with open(path_config, "r") as f:
    config_wl_experiment = yaml.safe_load(f)

# %%
# Compute the mask for each experiment
nside = 4096
for exp in experiments:
    print(exp)
    config_exp = config_wl_experiment[exp]
    type_ = config_exp["type"]
    if type_ == "catalog":
        # Compute the mask from the catalog
        catalog = fits.getdata(
            os.path.join(
                config_wl_experiment["dataset_directory"],
                config_wl_experiment[exp]["subdir"],
                config_wl_experiment[exp]["path"]
            )
        )

        ra = catalog[config_wl_experiment[exp]["ra_col"]]
        dec = catalog[config_wl_experiment[exp]["dec_col"]]

        theta = np.radians(90.0 - dec)
        phi = np.radians(ra)
        pix = hp.ang2pix(nside, theta, phi, lonlat=False)

        mask_ = np.bincount(pix, minlength=hp.nside2npix(nside)) > 0
        masks[exp] = mask_
    elif type_ == "mask":
        mask_ = hp.read_map(
            os.path.join(
                config_wl_experiment["dataset_directory"],
                config_wl_experiment[exp]["subdir"],
                config_wl_experiment[exp]["path"]
            )
        )
        masks[exp] = mask_ >0
    else:
        raise ValueError("The value of type is not supported.")

# %%
from healpy.rotator import Rotator

def add_galactic_plane(coord="G", color="gold", lw=1.5, ls="--", alpha=0.8):
    """
    Overlay the galactic plane on a healpy mollview plot.

    Parameters
    ----------
    coord : str
        Coordinate system of the map: "G" for Galactic (default), "C" for Equatorial.
    """
    ax = plt.gca()

    # Sample the galactic plane in Galactic coordinates
    l = np.linspace(0, 2 * np.pi, 1000)
    b = np.zeros_like(l)
    degree_offset = 10
    rad_offset = 10 * np.pi / 180
    b_p10 = np.ones_like(l)*rad_offset
    b_m10 = -np.ones_like(l)*rad_offset
    
    theta_gal = np.pi / 2 - b   # healpy colatitude
    theta_gal_p10 = np.pi / 2 - b_p10
    theta_gal_m10 = np.pi / 2 - b_m10
    phi_gal   = l

    # Rotate to the map's coordinate system if needed
    if coord == "C":
        rot = Rotator(coord=["G", "C"])
        theta_map, phi_map = rot(theta_gal, phi_gal)
        theta_map_p10, phi_map_p10 = rot(theta_gal_p10, phi_gal)
        theta_map_m10, phi_map_m10 = rot(theta_gal_m10, phi_gal)
    else:
        theta_map, phi_map = theta_gal, phi_gal
        theta_map_p10, phi_map_p10 = theta_gal_p10, phi_gal
        theta_map_m10, phi_map_m10 = theta_gal_m10, phi_gal

    hp.projplot(theta_map, phi_map, color="black")
    hp.projplot(theta_map_p10, phi_map_p10, color="black", linestyle="--")
    hp.projplot(theta_map_m10, phi_map_m10, color="black", linestyle="--")

# %%
colors = [
    "lightskyblue",
    "crimson",
    "C0",
    "C1",
    "C2"
]

npix = hp.nside2npix(nside)
combined_map = np.full(npix, np.nan)

survey_names = [
    r"Euclid DR3",
    r"UNIONS--3500",
    r"DES Y3",
    r"KiDS-1000",
    r"HSC Y3",
]

for i, (name, mask) in enumerate(masks.items()):
    combined_map[mask.astype(bool)] = i

from matplotlib.colors import BoundaryNorm, ListedColormap
# Build custom colormap
n = len(survey_names)
cmap_custom = ListedColormap(colors[:n])
norm = BoundaryNorm(np.arange(-0.5, n, 1), n)

# Plot with healpy
fig = plt.figure(figsize=(12, 6))
hp.mollview(
    combined_map,
    fig=fig.number,
    title="",
    cmap=cmap_custom,
    norm=norm,
    min=-0.5,
    max=n - 0.5,
    cbar = False,
    notext=False,
    unit="",
    bgcolor="white"
)
hp.graticule(dpar=30, dmer=45, alpha=0.3)

add_galactic_plane(coord="C", color="black", lw=1.5, ls="--", alpha=0.9)

# Add custom legend
patches = [
    mpatches.Patch(color=colors[i], label=name) for i, name in enumerate(survey_names)
]
patches.append(
    mlines.Line2D([], [], color="black", label="Galactic plane")
)
plt.legend(
    handles=patches,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.20),
    ncol=min(n, 3),
    frameon=True,
    fontsize=18
)

plt.tight_layout()

plt.savefig(snakemake.output[0], bbox_inches='tight')
plt.show()

# %%
