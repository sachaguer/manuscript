"""
Plots the scaling relation of different densities in the Universe with the scale factor to illustrate Section 1.3.2.
"""
# %%
# if interactive
import os
import sys
import logging
from pathlib import Path
from tqdm import tqdm

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.patches as mpatches
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import imageio.v3 as iio
import numpy as np
import seaborn as sns

# Import CLASS for the computations
from classy import Class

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

    snakemake = snakemake_interactive("rho_scaling_with_a", workdir="../")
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
# Create the Class object using LCDM
LCDM = Class()

# Default parameters
Omega_m, Omega_b, h, sigma_8, n_s, w = utils.get_cosmo_parameters(config)

# Update parameters in the Class object
LCDM.set({
    'Omega_cdm': Omega_m - Omega_b,
    'Omega_b': Omega_b,
    'h': h,
    'sigma8': sigma_8,
    'n_s': n_s,
    'w0_fld': w,
    'wa_fld': 0.0,
    'Omega_Lambda': 0.0,
})

# %%
# Compute the background
baLCDM = LCDM.get_background()
logging.info(baLCDM)

# %%
# Fetch quantities
z = baLCDM['z']
a = 1. / (1. + z)

rho_g = baLCDM['(.)rho_g']  # Photons
rho_ur = baLCDM['(.)rho_ur']  # massless neutrinos
rho_cdm = baLCDM['(.)rho_cdm']  # Cold dark matter
rho_b = baLCDM['(.)rho_b']  # Baryons
rho_lambda = baLCDM['(.)rho_fld']  # Cosmological constant / Dark energy
rho_m = rho_cdm + rho_b  # Total matter density
rho_r = rho_g + rho_ur  # Total radiation density

derived_params = LCDM.get_current_derived_parameters(
    ['z_rec', 'z_eq', 'age']
)
z_rec = derived_params['z_rec']
z_eq = derived_params['z_eq']
age = derived_params['age']

# %%
# Compute unit conversion from CLASS Mpc-2 to solar mass / Mpc^3

G = 4.30091e-9  # Mpc * (km/s)^2 / Msun
c = 299792.458  # km/s

conversion_factor = 3 * c**2 / (8 * np.pi * G)  # Msun / Mpc^3

# Apply the conversion factor
rho_r *= conversion_factor
rho_m *= conversion_factor
rho_lambda *= conversion_factor
rho_cdm *= conversion_factor
rho_b *= conversion_factor

# %%
# Update matplotlib rcparams
plt.rcParams.update({
    "figure.titlesize": 14,
    "figure.titleweight": "bold",
    "figure.autolayout": True,
    "axes.titlesize": 12,
    "legend.fontsize": 14,
    "lines.linewidth": 1.5,
    "lines.markersize" : 4,
    "axes.labelsize" : 14,
    "xtick.labelsize" : 12,
    "ytick.labelsize" : 12,
    "text.usetex" : True,
    "font.family" : "serif",
    "font.size": 14
})
# %%
# Plot the scaling relations
output_fig = snakemake.output[0]
fig, ax = plt.subplots()

# Plot the densities
ax.plot(a, rho_r, label=r"$\rho_{r} \propto a^{-4}$")
ax.plot(a, rho_m, label=r"$\rho_{m} \propto a^{-3}$")
ax.plot(a, rho_lambda, label=r"$\rho_{\rm DE} \propto a^{0}$")

# Add vertical lines for recombination and matter-radiation equality
ax.axvline(1.0 / (1.0 + z_eq), color='gray', linestyle='--')
ax.text(
    1.0 / (1.0 + z_eq) * 0.68, 1e16, "Matter-Radiation Equality",
    rotation=90, va='center', ha='left', color='black', fontsize=12
)
ax.axvline(1.0 / (1.0 + z_rec), color='gray', linestyle=':')
ax.text(
    1.0 / (1.0 + z_rec) * 0.70, 2e15, "Recombination (CMB)",
    rotation=90, va='center', ha='left', color='black', fontsize=12
)

ax.axvspan(
    1/(1 + 2.0), 1,
    color='gray', alpha=0.2,
    label="Probed by LSS observations"
)

ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlim(1e-5, 1)
ax.set_ylim(1e10, 1e27)
ax.set_xlabel("Scale factor $a$")
ax.set_ylabel(r"Density $\rho$ [M$_\odot$ Mpc$^{-3}$]")

# Add secondary x-axis in redshift (z = 1/a - 1) on the top
secax = ax.secondary_xaxis(
    'top',
    functions=(lambda a: 1.0 / a - 1.0, lambda z_val: 1.0 / (z_val + 1.0))
)

ax.text(
    0.6, 1.08, "Redshift $z$",
    transform=ax.transAxes,
    ha='center',
    va='bottom'
)
# Existing ticks
z_ticks = [1e5, 1e4, 1e2, 10, 1, 0]

# Add recombination and equality
z_ticks += [z_rec, z_eq]

secax.set_ticks(z_ticks)

secax.set_xticklabels([
    r"$10^5$",
    r"$10^4$",
    r"$10^2$",
    r"$10$",
    r"$1$",
    r"$0$",
    "",
    "",
])

# Manually add rotated labels for eq & rec
for z_val, label in [
    (z_eq, rf"$z_{{\rm eq}}={z_eq:.0f}$"),
    (z_rec, rf"$z_{{\rm rec}}={z_rec:.0f}$"),
]:
    ax.text(
        z_val, 1.02, label,
        transform=secax.get_xaxis_transform(),
        rotation=30,
        ha='center',
        va='bottom',
        fontsize=10
    )

ax.legend()

# Add the age of the Universe today
ax.text(
    0.02, 1e20, f"Age of Universe: {age:.2f} Gyr",
    va="center", ha="center"
)

plt.savefig(output_fig)
if ipython is not None:
    plt.show()
plt.close(fig)

# %%
logging.info("Generate a gif of the energy densities evolution with redshift")


logging.info("Compute the physical quantities to plot")
rho_crit_a = 3 * (LCDM.Hubble(1/a - 1) * c)**2 / (8 * np.pi * G)  # Critical density in Msun/Mpc^3

Omega_m_ = rho_m / rho_crit_a
Omega_r_ = rho_r / rho_crit_a
Omega_lambda_ = rho_lambda / rho_crit_a
Omega_cdm_ = rho_cdm / rho_crit_a
Omega_b_ = rho_b / rho_crit_a

# %%
logging.info("Setup the data")

labels = [
    "Dark Matter",
    "Baryons",
    "Radiation",
    "Dark Energy"
]
image_path = [
    snakemake.input.dark_matter_image,
    snakemake.input.baryon_image,
    snakemake.input.radiation_image,
    snakemake.input.dark_energy_image
]
bckg_img = [
    mpimg.imread(img_path_) for img_path_ in image_path
]

# %%
logging.info("Define utils functions")

def plot_image_in_wedge(ax, wedge, img):
    # Create a mask (clip path) based on the wedge's polygon
    # The wedge is a Path object
    path = wedge.get_path()
    
    
    # Create the image artist
    im = ax.imshow(img, extent=[-1, 1, -1, 1], origin='lower', zorder=0)
    
    # Apply the clip path (the wedge shape)
    im.set_clip_path(path, transform=ax.transData)
    return im

def set_texts(texts, fontsize=12, color='black'):
    for text in texts:
        text.set_fontsize(fontsize)
        text.set_color(color)

def add_rectangle_patch_behind_text(ax, text, width=0.3, height=0.1, color='black', alpha=0.5):
    # Get the text position in data coordinates
    x, y = text.get_position()
    
    rect = mpatches.Rectangle(
        (x - width/2, y - height/2), # Center offset
        width, height,
        facecolor=color,
        alpha=alpha,
        transform=ax.transData,
        zorder=text.get_zorder() - 1.0 # Ensure it's behind the text
    )
    
    # Add the patch to the axes
    ax.add_patch(rect)

def add_image_legend(ax, imgs, labels, x=1.05, y_start=0.85, dy=0.18, zoom=0.08, fontsize=12):
    for i, (img, label) in enumerate(zip(imgs, labels)):
        y = y_start - i * dy
        imagebox = OffsetImage(img, zoom=zoom)
        ab = AnnotationBbox(
            imagebox,
            (x, y),
            xycoords=ax.transAxes,   # fixed relative to axes, not data -> never moves
            frameon=True,
            pad=0.2,
            box_alignment=(0, 0.5)
        )
        ax.add_artist(ab)
        ax.text(
            x + 0.2, y, label,
            transform=ax.transAxes,
            va='center', fontsize=fontsize, color='white'
        )

def plot_timeline(
        ax,
        z_now,
        text_color='black'
    ):
    ax.set_facecolor('black')
    # Plot the densities
    ax.plot(a, rho_r, label=r"$\rho_{r} \propto a^{-4}$")
    ax.plot(a, rho_m, label=r"$\rho_{m} \propto a^{-3}$")
    ax.plot(a, rho_lambda, label=r"$\rho_{\rm DE} \propto a^{0}$")

    # Add vertical lines for recombination and matter-radiation equality
    ax.axvline(1.0 / (1.0 + z_eq), color='gray', linestyle='--')
    ax.text(
        1.0 / (1.0 + z_eq) * 0.68, 1e16, "Matter-Radiation Equality",
        rotation=90, va='center', ha='left', color=text_color, fontsize=12
    )
    ax.axvline(1.0 / (1.0 + z_rec), color='gray', linestyle=':')
    ax.text(
        1.0 / (1.0 + z_rec) * 0.70, 2e15, "Recombination (CMB)",
        rotation=90, va='center', ha='left', color=text_color, fontsize=12
    )

    ax.axvspan(
        1/(1 + 2.0), 1,
        color='whitesmoke', alpha=0.2,
        label="Probed by LSS observations"
    )

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(1e-5, 1)
    ax.set_ylim(1e10, 1e27)
    ax.set_xlabel("Scale factor $a$", color=text_color)
    ax.set_ylabel(r"Density $\rho$ [M$_\odot$ Mpc$^{-3}$]", color=text_color)

    # Make the ticks and tick labels visible on black
    ax.tick_params(axis='both', which='both', colors='white')

    # Make the spines (axis border lines) visible too
    for spine in ax.spines.values():
        spine.set_color('white')

    # Add secondary x-axis in redshift (z = 1/a - 1) on the top
    secax = ax.secondary_xaxis(
        'top',
        functions=(lambda a: 1.0 / a - 1.0, lambda z_val: 1.0 / (z_val + 1.0))
    )

    ax.text(
        0.6, 1.08, "Redshift $z$",
        transform=ax.transAxes,
        ha='center',
        va='bottom',
        color=text_color
    )
    # Existing ticks
    z_ticks = [1e5, 1e4, 1e2, 10, 1, 0]

    # Add recombination and equality
    z_ticks += [z_rec, z_eq]

    secax.set_ticks(z_ticks)

    secax.set_xticklabels([
        r"$10^5$",
        r"$10^4$",
        r"$10^2$",
        r"$10$",
        r"$1$",
        r"$0$",
        "",
        "",
    ])

    # Secondary axis needs its own tick_params + spine call
    secax.tick_params(axis='both', which='both', colors='white')
    secax.spines['top'].set_color('white')

    # Manually add rotated labels for eq & rec
    for z_val, label in [
        (z_eq, rf"$z_{{\rm eq}}={z_eq:.0f}$"),
        (z_rec, rf"$z_{{\rm rec}}={z_rec:.0f}$"),
    ]:
        ax.text(
            z_val, 1.02, label,
            transform=secax.get_xaxis_transform(),
            rotation=30,
            ha='center',
            va='bottom',
            fontsize=10,
            color="white"
        )

    ax.legend(
        facecolor='black',
        edgecolor='white',
        labelcolor='white'
    )

    # Add the age of the Universe today
    ax.text(
        0.02, 1e20, f"Age of Universe: {age:.2f} Gyr",
        va="center", ha="center", color='white'
    )
    
    ax.axvline(
        1.0 / (1.0 + z_now), color='red', linestyle='--',
    )

def plot_pie_chart_with_images(
        ax,
        sizes,
        z,
        bckg_imgs,
        labels,
        tol=1e-2,
        text_color='black',
        text_fontsize=14,
        autotext_color='white',
        autotext_fontsize=12
    ):
    # Filter out sizes below the tolerance# Apply the mask
    mask = np.array(sizes) > tol
    sizes = np.array(sizes)[mask]
    labels = [
        labels[i] for i in range(len(labels)) if mask[i]
    ]
    bckg_img = [
        bckg_imgs[i] for i in range(len(bckg_imgs)) if mask[i]
    ]


    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=None,
        colors=[None] * len(labels),  # Hide the default colors
        autopct=lambda pct: rf'${pct:.1f} \%$',
        startangle=90,
        textprops={'fontsize': 14, "color": "black"},
        wedgeprops={
            'facecolor': 'none',
            'edgecolor': 'white',
            'linewidth': 0.5
        } 
    )

    set_texts(texts, fontsize=text_fontsize, color=text_color)
    set_texts(autotexts, fontsize=autotext_fontsize, color=autotext_color)

    for text in autotexts:
        add_rectangle_patch_behind_text(ax, text, width=0.3, height=0.1, color='black', alpha=0.5)

    for i, wedge in enumerate(wedges):
        plot_image_in_wedge(ax, wedge, bckg_img[i])

    # Fixed-position legend instead of rotating labels
    add_image_legend(ax, bckg_img, labels, x=1.0, y_start=0.75, dy=0.18)

    ax.text(
        0.5, 1.05, f"Redshift $z = {z:.2f}$",
        color='white'
    )

    ax.set_aspect('equal')
    ax.axis('off')

    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)

def create_frame(
        sizes,
        z,
        bckg_imgs,
        labels,
        temp_frame_path,
        tol=1e-2,
        text_color='black',
        text_fontsize=14,
        autotext_color='white',
        autotext_fontsize=12
    ):
    # Create figure
    fig, axs = plt.subplots(
        nrows=1, ncols=2,
        figsize=(16,8),
        dpi=100
    )

    plot_timeline(
        axs[0],
        z,
        text_color=text_color,
    )

    plot_pie_chart_with_images(
        axs[1],
        sizes,
        z,
        bckg_imgs,
        labels,
        tol=tol,
        text_color=text_color,
        text_fontsize=text_fontsize,
        autotext_color=autotext_color,
        autotext_fontsize=autotext_fontsize
    )
    

    plt.savefig(temp_frame_path, pad_inches=0.05, facecolor='black')
    plt.close(fig)

# %%
logging.info("Get the frames indices")

frames_data = []
log_a = np.log10(a)
n_frames = 70  # total frames you want
log_a_samples = np.linspace(log_a[28000], log_a[-1], n_frames)
indices = np.searchsorted(log_a, log_a_samples)
indices = np.unique(indices)  # avoid duplicate frames if a is coarsely sampled


# %%
logging.info("Generate the frames")

frames_data = []
for idx in indices:
    z_val = z[idx]
    sizes = [
        Omega_cdm_[idx],
        Omega_b_[idx],
        Omega_r_[idx],
        Omega_lambda_[idx]
    ]
    frames_data.append((z_val, sizes))

frames = []
fig, ax = plt.subplots()

for (z_val, sizes) in tqdm(frames_data):
    # Save the current frame to a temporary file
    temp_frame_path = "figures/chap1/temp_frame.png"
    create_frame(
        sizes,
        z_val,
        bckg_img,
        labels,
        temp_frame_path,
        tol=1e-3,
        text_color='white',
        text_fontsize=14,
        autotext_color='white',
        autotext_fontsize=12
    )
    
    plt.close(fig)
    frames.append(iio.imread(temp_frame_path))
    os.remove(temp_frame_path) # Clean up

plt.close(fig)

# %%
logging.info("Save the gif")
output_gif = "figures/chap1/energy_component_pie_chart.gif"

iio.imwrite(
    output_gif, 
    frames, 
    duration=200, # Duration in milliseconds per frame
    loop=1
)

# %%
logging.info("Plot generation completed")


# %%

# %%
