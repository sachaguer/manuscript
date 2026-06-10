"""
Plots results from weak lensing analyses to illustrate the tension in S8 between low-redshift probes and CMB measurements, as discussed in Section 1.3.2.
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
import warnings
from getdist import plots, MCSamples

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

    snakemake = snakemake_interactive("S8_tension", workdir="../")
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
# Specify root path and configuration for the chains to be plotted
root_path = snakemake.input.chain_folder
experiment_chain_config = config["config_experiment_chain"]

# Load the experiment chain configuration
with open(experiment_chain_config, "r") as f:
    experiment_chain = yaml.safe_load(f)

wl_experiments = {
    "DES": {
        "type": "WL",
        "color": "C0",
    },
    "KiDS": {
        "type": "WL",
        "color": "C1",
    },
    "HSC": {
        "type": "WL",
        "color": "C2",
    },
    "DES+KiDS": {
        "type": "WL",
        "color": "C3",
    }
}

cmb_experiment = {
    "Planck": {
        "type": "CMB",
        "color": "C4",
    },
    "SPT": {
        "type": "CMB",
        "color": "C5",
    },
    "ACT": {
        "type": "CMB",
        "color": "C6",
    }
}

experiments = {
    "WL": wl_experiments,
    "CMB": cmb_experiment
}

root_name = [
    "Planck18",
    "DES_Y3",
    "DES_Y3_cell",
    "DES_Y6",
    "DES+KiDS",
    "KiDS-1000",
    "KiDS-1000_bp",
    "KiDS-1000_cosebis",
    "KiDS-Legacy",
    "KiDS-Legacy_bp",
    "KiDS-Legacy_cosebis",
    "HSC_Y3",
    "HSC_Y3_cell"
]

# %%
# Create paramnames file for gesdist if needed
for root in root_name:
    values_in_txt = experiment_chain[root].get("values_from_paper", False)
    if not values_in_txt:
        utils.make_paramnames_file(root, root_path, experiment_chain[root])

# %%
# Read the chains
g = plots.get_subplot_plotter(width_inch=30)
g.settings.axes_fontsize=60
g.settings.axes_labelsize=60
g.settings.alpha_filled_add = 0.7
g.settings.legend_fontsize = 60

chains = []

for root in root_name:
    values_in_txt = experiment_chain[root].get("values_from_paper", False)
    if not values_in_txt:
        chain = utils.read_chain(g, root, root_path, experiment_chain[root])
        chains.append(chain)
    else:
        chains.append(None)

# %%
name_list = ['OMEGA_M','ombh2','h0','n_s','SIGMA_8','S_8','s_8_input', 'logt_agn','a','m1','bias_1']
label_list = [r'\Omega_{\rm m}', r'\omega_b h^2', r'h_0', r'n_s', r'\sigma_8', r'S_8', r'S_8', r'\log T_{\rm AGN}', r'A_{\rm IA}', r'm_1', r'\Delta z_1']

for i, chain in enumerate(chains):
    print(experiment_chain[root_name[i]]["legend_label"])
    values_in_txt = experiment_chain[root_name[i]].get("values_from_paper", False)
    if values_in_txt:
        print("Values from txt, skipping paramnames adjustment.")
        continue
    param_names = chain.getParamNames()
    for name, label in zip(name_list, label_list):
        try:
            param_names.parWithName(name).label = label
        except:
            warnings.warn(f"Parameter {name} not found in chain.")

# %%
for i, chain in enumerate(chains):
    values_in_txt = experiment_chain[root_name[i]].get("values_from_paper", False)
    if values_in_txt:
        print("Values from txt, skipping paramnames adjustment.")
        continue
    if experiment_chain[root_name[i]]["convert_omega_m"]:
        utils.adjust_paramname_chain(chain, 'omega_m', 'OMEGA_M', r'\Omega_{\rm m}')
    
    if root_name[i] == "DES_Y3" or root_name[i] == "DES_Y3_cell":
        utils.derive_parameter_S8(chain)

# %%
# Compute the constraints
param_values = np.array(["# Expt", "Colour", "S8_Mean", "S8_low", "S8_high",  "sigma_8_Mean", "sigma_8_low", "sigma_8_high", "Omega_m_Mean", "Omega_m_low", "Omega_m_high"])

for i, chain in enumerate(chains):
    values_in_txt = experiment_chain[root_name[i]].get("values_from_paper", False)
    if values_in_txt:
        print(root_name[i])
        path_constraints = os.path.join(root_path, experiment_chain[root_name[i]]["chain_folder"], experiment_chain[root_name[i]]["chain_path"])
        experiment_constraints = np.loadtxt(path_constraints)

        experiment_label = experiment_chain[root_name[i]]["legend_label"]
        experiment_type = experiment_chain[root_name[i]]["type"]
        experiment_color = experiments[experiment_type][experiment_chain[root_name[i]]["experiment"]]["color"]
        param_values = np.vstack((
            param_values,
            [
                experiment_label,
                experiment_color,
                experiment_constraints[0],
                experiment_constraints[1],
                experiment_constraints[2],
                experiment_constraints[3],
                experiment_constraints[4],
                experiment_constraints[5],
                experiment_constraints[6],
                experiment_constraints[7],
                experiment_constraints[8],
            ]
        ))
    else:
        print(chain.root)
        margestats = chain.getMargeStats()
        likestats = chain.getLikeStats()

        s8_stats = margestats.parWithName('S_8')
        sigma8_stats = margestats.parWithName('SIGMA_8')
        omegam_stats = margestats.parWithName('OMEGA_M')

        chain_experiment = experiment_chain[root_name[i]]["experiment"]
        chain_experiment_type = experiment_chain[root_name[i]]["type"]
        experiment_label = experiment_chain[root_name[i]]["legend_label"]
        experiment_color = experiments[chain_experiment_type][chain_experiment]["color"]

        param_values = np.vstack((
            param_values,
            [
                experiment_label,
                experiment_color,
                s8_stats.mean,
                s8_stats.mean-s8_stats.limits[0].lower,
                s8_stats.limits[0].upper-s8_stats.mean,
                sigma8_stats.mean,
                sigma8_stats.mean - sigma8_stats.limits[0].lower,
                sigma8_stats.limits[0].upper - sigma8_stats.mean,
                omegam_stats.mean,
                omegam_stats.mean - omegam_stats.limits[0].lower,
                omegam_stats.limits[0].upper - omegam_stats.mean,
            ]
        ))
print(param_values)
np.savetxt(f"param_values.txt", param_values, fmt=['%s' for i in range(11)], delimiter=';')

# %%
cosmo = np.loadtxt(f"param_values.txt",
            dtype={'names': ('Expt', 'colour', 's8_mean', 's8_low', 's8_high', 'sigma8_mean', 'sigma8_low', 'sigma8_high', 'omegam_mean', 'omegam_low', 'omegam_high'),
                   'formats': ('U250', 'U20', 'U20', 'U20', 'U20', 'U20', 'U20', 'U20', 'U20', 'U20', 'U20')}, skiprows=1, delimiter=';')
# Get the plotting data
expt = cosmo['Expt']
colours =  cosmo['colour']
s8_mean = cosmo['s8_mean'].astype(np.float64)
s8_low = cosmo['s8_low'].astype(np.float64)
s8_high = cosmo['s8_high'].astype(np.float64)
sigma8_mean = cosmo['sigma8_mean'].astype(np.float64)
sigma8_low = cosmo['sigma8_low'].astype(np.float64)
sigma8_high = cosmo['sigma8_high'].astype(np.float64)
omegam_mean = cosmo['omegam_mean'].astype(np.float64)
omegam_low = cosmo['omegam_low'].astype(np.float64)
omegam_high = cosmo['omegam_high'].astype(np.float64)

# %%
# Produce the whisker plot
from matplotlib.gridspec import GridSpec

output_fig = snakemake.output[0]

fig = plt.figure(figsize=(10, 6))
gs = GridSpec(1, 3, width_ratios=[1, 0.5, 0.5])
ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1], sharey=ax1)
ax3 = fig.add_subplot(gs[2], sharey=ax1)

axs = [ax1, ax2, ax3]

params = [
    (s8_mean, s8_low, s8_high, r"$S_8$"),
    (sigma8_mean, sigma8_low, sigma8_high, r"$\sigma_8$"),
    (omegam_mean, omegam_low, omegam_high, r"$\Omega_{\rm m}$"),
]
reference = "\\textit{Planck} 2018"
separation_after = [
    "\\textit{Planck} 2018",
    "DES Y6 $\\xi_\\pm(\\vartheta)$",
    "KiDS-Legacy $E_n$",
]
list_section_index = [
    r"(ii)",
    r"(iii)",
    r"(iv)",
    r"(v)",
    r"(vi)",
    r"(vii)"
]

preliminary_watermark = False
blind_axes = False
row_spacing = 0.1

index_ref = np.where(expt == reference)[0][0]

y = np.arange(len(expt))
for ax, param in zip(axs, params):
    means, lows, highs, label = param
    for i, mean, low, high, color in zip(y, means, lows, highs, colours):
        ax.errorbar(mean, 0.05+i*row_spacing, xerr=np.array([low, high])[:, None], fmt='o', color=color, ecolor=color, elinewidth=2, capsize=3)
    ax.set_xlabel(label, fontsize=14)
        
    ax.grid(False)
    ax.tick_params(axis='y', left=False, labelleft=False)
    if label == r"$S_8$":
        ax.axvspan(s8_mean[index_ref] - s8_low[index_ref], s8_mean[index_ref] + s8_high[index_ref], color=colours[index_ref], alpha=0.2)
        ax.set_xlim(0.25, 0.95)
        if blind_axes:
            ref_tick = np.mean(s8_mean[:4])
            ax.set_xticks(
                [ref_tick + i*0.1 for i in range(-5, 5)], labels=[]
            )
    elif label == r"$\sigma_8$":
        ax.axvspan(sigma8_mean[index_ref] - sigma8_low[index_ref], sigma8_mean[index_ref] + sigma8_high[index_ref], color=colours[index_ref], alpha=0.2)
        ax.set_xlim(0.5, 1.2)
        if blind_axes:
            ref_tick = np.mean(sigma8_mean[:4])
            ax.set_xticks(
                [ref_tick + i*0.2 for i in range(-2, 2)], labels=[]
            )
    elif label == r"$\Omega_{\rm m}$":
        ax.axvspan(omegam_mean[index_ref] - omegam_low[index_ref], omegam_mean[index_ref] + omegam_high[index_ref], color=colours[index_ref], alpha=0.2)
        ax.set_xlim(0.1, 0.5)
        if blind_axes:
            ref_tick = np.mean(omegam_mean[:4])
            ax.set_xticks(
                [ref_tick + i*0.1 for i in range(-2, 3)], labels=[]
            )


axs[0].set_yticks(0.05+y*row_spacing)
axs[0].set_yticklabels([])
for label, color in zip(expt, colours):
    axs[0].text(0.26, 0.05 + row_spacing * np.where(expt == label)[0][0], label, fontsize=12, ha='left', va='center', color=color)
    if label != reference:
        index = np.where(expt == label)[0][0]
        s8_tension = utils.get_sigma_tension(
            s8_mean[index], s8_low[index], s8_high[index],
            s8_mean[index_ref], s8_low[index_ref], s8_high[index_ref]
        )
        sign_str = "+" if s8_tension > 0 else "-"
        axs[0].text(0.95, 0.05 + row_spacing * index, rf"${sign_str}{np.abs(s8_tension):.2f}" + r"\, \sigma$", fontsize=10, ha='right', va='center', color=color)
# Add separation lines
for i, sep in enumerate(separation_after):
    index_sep = np.where(expt == sep)[0][0]
    for ax in axs:
        ax.axhline(row_spacing * (index_sep + 1), color='black', linestyle='dotted', linewidth=1)
        axs[0].text(0.25, 0.05 + row_spacing * (index_sep + 1), 
            list_section_index[i], fontsize=14, fontweight='bold', va='center', ha='right')


# --- Add section labels (i), (ii)) ---
axs[0].text(0.25, 0.05, 
            r"(i)", fontsize=14, fontweight='bold', va='center', ha='right')

if preliminary_watermark:
    plt.figtext(0.5, 0.5, 'PRELIMINARY',
            fontsize=50, color='gray',
            ha='center', va='center',
            alpha=0.3, rotation=330)

plt.gca().invert_yaxis()

plt.tight_layout()

#Save pdf
plt.savefig(output_fig)
if ipython is not None:
    plt.show()
plt.close(fig)
# %%
