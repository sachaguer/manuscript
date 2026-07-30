"""
Script to create images from EDFN with UNIONS and Euclid for a comparison of the image quality.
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
from astroquery.esa.euclid.core import EuclidClass
import pandas as pd
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.visualization import astropy_mpl_style, ImageNormalize, PercentileInterval, AsinhStretch, LogStretch, SqrtStretch
from astropy.table import Table
from astropy.wcs import WCS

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

    snakemake = snakemake_interactive('image_unions_vs_euclid', workdir="../")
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
plt.style.use(astropy_mpl_style)
plt.rcParams.update(
    {'text.usetex': True}
)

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
# Choosing the archive environment
Euclid = EuclidClass(environment="PDR")

# %%
# find images
ra = 268.26
dec = 65.54

coord = SkyCoord(ra, dec, frame='icrs', unit='deg')
radius = u.Quantity(0.5, u.deg)

j = Euclid.cone_search(
    coordinate=coord,
    radius=radius,
    table_name="sedm.mosaic_product",
    ra_column_name="ra",
    dec_column_name="dec",
    columns="*", async_job=True
)

cone_results = j.get_results()
logging.info("Found {} results".format(len(cone_results)))

# %%
current_folder = os.path.basename(os.getcwd())

# %%
# field of view in arcminutes
fov = 2

# %%
# Loop over desired filters
desired_filters = {
    "VIS", "NIR_H", "NIR_J", "NIR_Y", "HSC_g", "MEGACAM_r", "PANSTARRS_i"
}

for filter_name in desired_filters:
    logging.info(f"\nFilter: {filter_name}")

    # Find the first matching row with the desired filter
    matching_rows = [row for row in cone_results if row["filter_name"] == filter_name]

    if not matching_rows:
        logging.warning(f"No result found for filter {filter_name}")
        continue

    example_file = matching_rows[0]

    logging.info(f"Instrument: {example_file['instrument_name']}")
    logging.info(f"File path: {example_file['file_path'] + '/' + example_file['file_name']}")

    # Download cutout
    saved_cutout_filepath = Euclid.get_cutout(
        file_path=example_file["file_path"] + "/" + example_file["file_name"],
        instrument=example_file["instrument_name"],
        id=example_file["tile_index"],
        coordinate=coord,
        radius= fov * u.arcmin,
        output_file=f'./data/cutouts/0_{filter_name}.fits'
    )

# %%
def get_images(red_file_name, green_file_name, blue_file_name):
    # Load the bleu WCS, so we can correctly annotate the image
    b_wcs = WCS (fits.open( blue_file_name )[0].header)
    b_cutout = fits.getdata(blue_file_name)
    g_cutout = fits.getdata(green_file_name)
    r_cutout = fits.getdata(red_file_name)

    return r_cutout, g_cutout, b_cutout, b_wcs


# %%
# Load euclid images
euclid_H_image, euclid_J_image, euclid_VIS_image, euclid_VIS_wcs = get_images(
    './data/cutouts/0_NIR_H.fits',
    './data/cutouts/0_NIR_J.fits',
    './data/cutouts/0_VIS.fits'
)


# %%
# We scale the pixel value to make reasonable scale images
transform = AsinhStretch() + PercentileInterval(99.7)
transform_alt = AsinhStretch() + PercentileInterval(99.7)

# %%
r_scaled = transform( euclid_H_image )
g_scaled = transform( euclid_J_image )
b_scaled = transform_alt( euclid_VIS_image )

# %%
pixel_value_bins = np.linspace( 0 , 1 , 100 )
pixel_value_cents = ( pixel_value_bins[1:] + pixel_value_bins[:-1] )/2.

# %%
r_counts, _ = np.histogram( r_scaled , bins = pixel_value_bins )
g_counts, _ = np.histogram( g_scaled , bins = pixel_value_bins )
b_counts, _ = np.histogram( b_scaled , bins = pixel_value_bins )

# %%
plt.figure( figsize = ( 10 , 8 ) )
plt.plot( pixel_value_cents , r_counts , 'r' )
plt.plot( pixel_value_cents , g_counts , 'g' )
plt.plot( pixel_value_cents , b_counts , 'b' )

# %%
euclid_image = np.dstack(
    [
        r_scaled,
        g_scaled,
        b_scaled
    ]
)

# %%
fig = plt.figure(figsize=( 16,  16 ))  # Adjust size as needed
ax = fig.add_subplot(1, 1, 1, projection = euclid_VIS_wcs )

ax.imshow( euclid_image , origin='lower')
ax.set_title(r'\textit{Euclid} VIS-$YH$', fontsize=60)
ax.set_xlabel('Right Ascension', fontsize=60)
ax.set_ylabel('Declination', fontsize=60)
ax.tick_params(axis='both', which='major', labelsize=60)

plt.tight_layout()
# sometimes it does not display properly, so we can save and look at the png
plt.savefig('figures/chap2/EDFN_euclid.pdf')
plt.show()

# %%
fig = plt.figure(figsize=( 16,  16 ))  # Adjust size as needed
ax = fig.add_subplot(1, 1, 1)

ax.imshow( euclid_image , origin='lower')

ax.axis('off')

plt.tight_layout()
# sometimes it does not display properly, so we can save and look at the png
plt.savefig('figures/chap2/EDFN_euclid.png')
plt.show()

# %%
fig = plt.figure(figsize=( 16,  16 ))  # Adjust size as needed
ax = fig.add_subplot(1, 1, 1, projection = euclid_VIS_wcs )

ax.imshow( b_scaled , origin='lower', cmap='gray')
ax.set_title(r'\textit{Euclid} VIS', fontsize=60)
ax.set_xlabel('Right Ascension', fontsize=60)
ax.set_ylabel('Declination', fontsize=60)
ax.tick_params(axis='both', which='major', labelsize=60)
plt.tight_layout()
# sometimes it does not display properly, so we can save and look at the png
plt.savefig('figures/chap2/EDFN_euclid_VIS.pdf')
plt.show()

# %%
fig = plt.figure(figsize=( 16,  16 ))  # Adjust size as needed
ax = fig.add_subplot(1, 1, 1)

ax.imshow( b_scaled , origin='lower', cmap='gray')

ax.axis('off')

plt.tight_layout()
# sometimes it does not display properly, so we can save and look at the png
plt.savefig('figures/chap2/EDFN_euclid_VIS.png')
plt.show()

# %%
# Making an image of the same field using UNIONS data
panstarrs_i_image, megacam_r_image, hsc_g_image, unions_wcs = get_images(
    './data/cutouts/0_PANSTARRS_i.fits',
    './data/cutouts/0_MEGACAM_r.fits',
    './data/cutouts/0_HSC_g.fits'
)

# %%
# Modify the percentile interval value and try different values for clipping or different stretches like SqrtStretch(), LogStretch()
transform_r = AsinhStretch() + PercentileInterval(99.5)
transform_g = AsinhStretch() + PercentileInterval(99.6)
transform_b = AsinhStretch() + PercentileInterval(99.7)

# %%
r_scaled = transform_r( panstarrs_i_image )
g_scaled = transform_g( megacam_r_image )
b_scaled = transform_b( hsc_g_image )

# %%
r_counts, _ = np.histogram( r_scaled , bins = pixel_value_bins )
g_counts, _ = np.histogram( g_scaled , bins = pixel_value_bins )
b_counts, _ = np.histogram( b_scaled , bins = pixel_value_bins )

# %%
plt.figure( figsize = ( 10 , 8 ) )
plt.plot( pixel_value_cents , r_counts , 'r' )
plt.plot( pixel_value_cents , g_counts , 'g' )
plt.plot( pixel_value_cents , b_counts , 'b' )

# %%
unions_image = np.dstack(
    [
        r_scaled,
        g_scaled,
        b_scaled
    ]
)

# %%
fig = plt.figure(figsize=( 16,  16 ))  # Adjust size as needed
ax = fig.add_subplot(1, 1, 1, projection = unions_wcs )

ax.imshow( unions_image , origin='lower')
ax.set_title(r'UNIONS $irg$-bands', fontsize=60)
ax.set_xlabel('Right Ascension', fontsize=60)
ax.set_ylabel('Declination', fontsize=60)
ax.tick_params(axis='both', which='major', labelsize=60)

plt.tight_layout()
# sometimes it does not display properly, so we can save and look at the png
plt.savefig('figures/chap2/EDFN_unions.pdf')
plt.show()

# %%
fig = plt.figure(figsize=( 16,  16 ))  # Adjust size as needed
ax = fig.add_subplot(1, 1, 1)

ax.imshow( unions_image , origin='lower')

ax.axis('off')

plt.tight_layout()
# sometimes it does not display properly, so we can save and look at the png
plt.savefig('figures/chap2/EDFN_unions.png')
plt.show()

# %%
# Plot megacam alone
fig = plt.figure(figsize=( 16,  16 ))  # Adjust size as needed
ax = fig.add_subplot(1, 1, 1, projection = unions_wcs )

ax.imshow( g_scaled , origin='lower', cmap='gray')
ax.set_title('UNIONS MEGACAM $r$-band', fontsize=60)
ax.set_xlabel('Right Ascension', fontsize=60)
ax.set_ylabel('Declination', fontsize=60)
ax.tick_params(axis='both', which='major', labelsize=60)

plt.tight_layout()
# sometimes it does not display properly, so we can save and look at the png
plt.savefig('figures/chap2/EDFN_unions_megacam.pdf')
plt.show()
# %%
