"""
Plotting script for the shear spin-2 field.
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

    snakemake = snakemake_interactive("shear_spin_two", workdir="../")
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
# Load parameters
colorbar = params["colorbar"]
e1 = params["e1"]
e2 = params["e2"]
n_ellipse = params["n_ellipse"]

# %%
# Write a function to plot an ellipse given its ellipticity components e1 and e2

def plot_ellipse(e1, e2, ax=None, scale=1.0, **kwargs):
    """
    Plot an ellipse given its ellipticity components e1 and e2.

    Parameters:
    -----------
    e1 : float
        First ellipticity component.
    e2 : float
        Second ellipticity component.
    ax : matplotlib.axes.Axes, optional
        The axes on which to plot the ellipse. If None, uses the current axes.
    **kwargs:
        Additional keyword arguments passed to matplotlib.patches.Ellipse.
    """
    if ax is None:
        ax = plt.gca()

    # Calculate the ellipticity magnitude and angle
    e = np.sqrt(e1**2 + e2**2)
    angle = 0.5 * np.arctan2(e2, e1) * 180 / np.pi  # Convert to degrees

    # Define the ellipse parameters
    width = 2 * (1 + e) * scale # Major axis length
    height = 2 * (1 - e) * scale # Minor axis length

    # Create the ellipse patch
    from matplotlib.patches import Ellipse
    ellipse = Ellipse((e1, e2), width, height, angle=angle, **kwargs)

    # Add the ellipse to the axes
    ax.add_patch(ellipse)
    ax.set_aspect('equal')

# %%
fig, ax = plt.subplots(figsize=(6, 6))

# Colormap for the ellipses
cmap = sns.cubehelix_palette(start=.5, rot=-.5, as_cmap=True)

# Plot a circular source at the origin
plot_ellipse(0., 0., ax=ax, scale=0.1, linewidth=1, edgecolor='black', facecolor='none')

# Create a "nomr" to map angles to colormap
norm = plt.Normalize(vmin=0, vmax=np.pi)

for i in range(n_ellipse):
    rotation_angle = i * 180 / n_ellipse

    #Rotate the angles
    shear = e1 + 1j * e2
    shear_rot = shear * np.exp(2j * np.radians(rotation_angle))
    e1_rot = np.real(shear_rot)
    e2_rot = np.imag(shear_rot)

    # Color determined by angle
    color = cmap(norm(np.radians(rotation_angle)))

    plot_ellipse(
        e1_rot,
        e2_rot,
        ax=ax,
        scale=0.08,
        linewidth=1,
        facecolor='none',
        edgecolor=color
    )

# Plot a last ellipse for a rotation of pi
rotation_angle = 180
shear = e1 + 1j * e2
shear_rot = shear * np.exp(2j * np.radians(rotation_angle))
e1_rot = np.real(shear_rot)
e2_rot = np.imag(shear_rot)
color = cmap(norm(np.radians(rotation_angle)))
plot_ellipse(
    e1_rot,
    e2_rot,
    ax=ax,
    scale=0.10,
    linewidth=1,
    linestyle='--',
    facecolor='none',
    edgecolor=color
)

# Create a ScalarMappable only for colorbar
from matplotlib.cm import ScalarMappable
sm = ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])  # Only needed for the colorbar

# Add colorbar
divider = make_axes_locatable(ax)
cax = divider.append_axes("right", size="5%", pad=0.1)
cbar = plt.colorbar(sm, cax=cax, orientation='vertical', pad=0.1)
cbar.set_label('Rotation Angle (radians)', rotation=270, labelpad=15)

# Set the ticks
ticks = [0., np.pi/6, np.pi/3, np.pi/2, 2*np.pi/3, 5*np.pi/6, np.pi]
tick_labels = [r"$0$", r"$\frac{\pi}{6}$", r"$\frac{\pi}{3}$", r"$\frac{\pi}{2}$", r"$\frac{2\pi}{3}$", r"$\frac{5\pi}{6}$", r"$\pi$"]
cbar.set_ticks(ticks)
cbar.set_ticklabels(tick_labels, fontsize=14)

ax.set_xlim(-0.66, 0.66)
ax.set_ylim(-0.66, 0.66)

ax.set_xlabel(r"$\gamma_1$")
ax.set_ylabel(r"$\gamma_2$")

plt.savefig(snakemake.output[0], bbox_inches='tight')
if ipython is not None:
    plt.show()
plt.close()

logging.info("Plot saved successfully")
# %%
