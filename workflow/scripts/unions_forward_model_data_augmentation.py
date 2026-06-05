"""
Script to perform the validation of the UNIONS forward model based on the GowerStreet simulations.
Illustration of the data augmentation with UNIONS footprint.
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
from UNIONS_fm.utils import downgrade_mask, get_rotation, load_sources, rotate_gals
import healpy as hp
from tqdm import tqdm

# Import utils toolbox
import utils as phd_utils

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

    snakemake = snakemake_interactive("unions_forward_model_data_augmentation", workdir="../")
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
config_forward_model_path = config.get("config_unions_fm")
with open(config_forward_model_path, "r") as f:
    config_forward_model = yaml.safe_load(f)

# %%
path_gal = '/n17data/UNIONS/WL/v1.4.x/v1.4.6/unions_shapepipe_cut_struc_2024_v1.4.6.fits'

sources = load_sources(path_gal, config_forward_model['shape_noise'])

# %%
nside = 512

theta_src = (90-sources[1])*np.pi/180
phi_src = sources[0]*np.pi/180

pix_src = hp.ang2pix(512, theta_src, phi_src)

unique_pix_src, idx_src, idx_rep_src = np.unique(pix_src, return_index=True, return_inverse=True)

n_gal_src = np.zeros(hp.nside2npix(nside))
n_gal_src[unique_pix_src] = np.bincount(idx_rep_src, weights=sources[4])

mask_src = n_gal_src!=0

# %%
hp.mollview(mask_src)
plt.show()

# %%
masks = [mask_src]

n_mask = 5

for i in tqdm(range(1, n_mask)):
    ra_2, dec_2, e1_2, e2_2 = rotate_gals(sources[0], sources[1], sources[2], sources[3], i*360/n_mask, 0)

    pix_2 = hp.ang2pix(512, (90-dec_2)*np.pi/180, ra_2*np.pi/180)

    mask_2 = np.zeros(hp.nside2npix(512))
    mask_2[pix_2] = 1

    masks.append(mask_2)

masks = np.array(masks)


# %%
hp.mollview(np.sum(masks, axis=0))

plt.savefig(snakemake.output[0])
plt.show()

# %%
