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
N_GALAXIES = 200
SEED = 42
np.random.seed(SEED)

# %%
# Generate random galaxy field
# Uniform positioning in a circle 200x200 box
galaxy_x_pos = np.random.uniform(-100, 100, N_GALAXIES)
galaxy_y_pos = np.random.uniform(-100, 100, N_GALAXIES)

# Random orientations
fixed_major_axis = 5.0
position_angle = np.random.uniform(0, 2*np.pi, N_GALAXIES)
ellipticity = np.random.uniform(0, 0.8, N_GALAXIES)

major_axes = np.full(N_GALAXIES, fixed_major_axis)
minor_axes = major_axes * (1 - ellipticity)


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
plt.show()


# %%
