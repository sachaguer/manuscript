"""
Script to validate jaxili using the two moons benchmark task.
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
import jax
import jax.numpy as jnp
import sbi
from sbi.utils import BoxUniform
from sbi.inference import NPE as NPE_torch
from jaxili.inference import NPE, NLE
import sbibm
import torch
from getdist import MCSamples, plots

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

    snakemake = snakemake_interactive("jaxili_two_moons", workdir="../")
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
# Show which device is used
logging.info(f"Using device: {jax.devices()[0]}")

# %%
# Set the random seed
master_key = jax.random.PRNGKey(0)

# %%
device_torch = 'cuda' if torch.cuda.is_available() else 'cpu'
logging.info(f"Using PyTorch device: {device_torch}")

# %%
# Define the task with sbibm
task = sbibm.get_task("two_moons")
prior = task.get_prior()
simulator = task.get_simulator()
reference_samples = jnp.array(
    task.get_reference_posterior_samples(num_observation=1)
)
observation = jnp.array(
    task.get_observation(num_observation=1)
)
truth = jnp.array(
    task.get_true_parameters(num_observation=1).flatten()
)

dim_theta = truth.shape[0]
dim_obs = observation.shape[1]

print(f"Dim theta: {dim_theta}, Dim obs: {dim_obs}")
print(f"True parameters: {truth}")

# %%
# Generate samples for training 
n_simulations = 5_000
theta = prior(num_samples=n_simulations)
x = simulator(theta)
theta, x = np.array(theta, dtype=np.float32), np.array(x, dtype=np.float32)


# %%
# First train using jaxili NPE
inference_jax_npe = NPE()

inference_jax_npe = inference_jax_npe.append_simulations(theta, x)

# %%
#Specify a checkpoint to save the weights
ckpt_path = "./data/chap6/"
ckpt_path = os.path.abspath(ckpt_path)

num_epochs = 500

learning_rate = 2e-4

metrics, density_estimator_jax = inference_jax_npe.train(
    checkpoint_path=ckpt_path,
    learning_rate=learning_rate,
)

# %% 
# Train NPE with sbi
prior_sbi = BoxUniform(
    low=-torch.ones(2), high=torch.ones(2), device=device_torch
)

# Create the inference object
inference_sbi_npe = NPE_torch(prior=prior_sbi, device=device_torch)
theta_, sim_ = inference_jax_npe._train_dataset[:]
theta_, sim_ = torch.tensor(theta, dtype=torch.float32).to(device_torch), torch.tensor(sim, dtype=torch.float32).to(device_torch)

# %%
# Append simulations
inference_sbi_npe = inference_sbi_npe.append_simulations(theta_, sim_)
density_estimator_sbi = inference_sbi_npe.train()

# %%
#Build the posterior object
posterior_sbi = inference_sbi_npe.build_posterior()

# Samples from sbi
samples_sbi = posterior_sbi.sample((10_000,), x=torch.from_numpy(np.array(observation)).to(device_torch))
samples_sbi = samples_sbi.cpu().numpy()

# %%
#Make the contour plot
labels = [rf'\omega_{i}' for i in range(dim_theta)]

reference_samples_gd = MCSamples(
    samples=reference_samples,
    names=labels,
    labels=labels
)

jax_npe_samples_gd = MCSamples(
    samples=density_estimator_jax.sample(num_samples=10_000, y=observation, key=master_key),
    names=labels,
    labels=labels
)

sbi_npe_samples_gd = MCSamples(
    samples=samples_sbi,
    names=labels,
    labels=labels
)

g = plots.get_subplot_plotter()

g.settings.figure_legend_frame = False
g.settings.alpha_filled_add = 0.4

g.triangle_plot([reference_samples_gd, jax_npe_samples_gd, sbi_npe_samples_gd],
                filled=[False, True],
                legend_labels=["Reference", r"\texttt{JaxILI} NPE", r"\texttt{sbi} NPE"],
                legend_loc="upper right",
                line_args=[
                    {'color': 'black'},
                    {'color': 'C0'},
                    {'color': 'C1'}
                ],
                contour_colors=['black', 'C0', 'C1'],
                markers={
                    label: val for label, val in zip(labels, truth) 
                }
)

g.export("figures/chap6/jaxili_vs_sbi_two_moons.pdf")
plt.show()

# %%
# Train Jaxili using NLE
# %%
# First train using jaxili NPE
inference_jax_nle = NLE()

inference_jax_nle = inference_jax_nle.append_simulations(theta, x)

# %%
#Specify a checkpoint to save the weights
ckpt_path = "./data/chap6/"
ckpt_path = os.path.abspath(ckpt_path)

num_epochs = 500

learning_rate = 2e-4

metrics, density_estimator_jax_nle = inference_jax_nle.train(
    checkpoint_path=ckpt_path,
    learning_rate=learning_rate,
)

# %%
# Define the prior in NLE with the numpyro interface
import numpyro.distributions as dist

prior_distr_pyro = dist.Uniform(
    low=-jnp.ones(2), high=jnp.ones(2)
)

# %%
# Build the posterior object
posterior_jax_nle = inference_jax_nle.build_posterior(
    prior_distr = prior_distr_pyro
)

# %%
# Sample from the posterior
samples_jax_nle = posterior_jax_nle.sample(
    num_samples=10_000,
    x=observation,
    key=master_key
)

# %%
# Do the gestdist plot
jax_nle_samples_gd = MCSamples(
    samples=samples_jax_nle,
    names=labels,
    labels=labels
)

g = plots.get_subplot_plotter()

g.settings.figure_legend_frame = False
g.settings.alpha_filled_add = 0.4

g.triangle_plot(
    [reference_samples_gd, jax_npe_samples_gd, jax_nle_samples_gd],
    filled=[False, True, True],
    legend_labels=["Reference", r"\texttt{JaxILI} NPE", r"\texttt{JaxILI} NLE"],
    legend_loc="upper right",
    line_args=[
        {'color': 'black'},
        {'color': 'C0'},
        {'color': 'C2'}
    ],
    contour_colors=['black', 'C0', 'C2'],
    markers={
        label: val for label, val in zip(labels, truth) 
    }
)

g.export("figures/chap6/jaxili_npe_nle_two_moons.pdf")
plt.show()

# %%
# Do a TARP coverage plot for the NPE
from jaxili.validation import get_tarp_coverage

posterior_jax_npe = inference_jax_npe.build_posterior()


# %%
# Generate test simulations for the tarp coverage
n_simulations = 1000
theta_test = prior(num_samples=n_simulations)
x_test = simulator(theta_test)
theta_test, x_test = np.array(theta_test, dtype=np.float32), np.array(x_test, dtype=np.float32)

# %%
output_tarp = get_tarp_coverage(
    posterior_jax_npe,
    x_test,
    theta_test,
    key=master_key,
    num_samples=10_000,
    num_simulations=1_000
)

# %%
plt.figure()

plt.plot(output_tarp[0], output_tarp[1], label=r"\texttt{JaxILI} NPE")
plt.plot([0, 1], [0, 1], c='k', ls='--', label="Expectation")

plt.xlabel(r"Credibility values $\alpha$")
plt.ylabel("Expected coverage")
plt.legend()

plt.savefig("figures/chap6/jaxili_npe_tarp_coverage_two_moons.pdf")
plt.show()

# %%
