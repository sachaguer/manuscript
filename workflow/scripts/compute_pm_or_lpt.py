"""
Script to plot PM simulation results versus LPT results.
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

# Import jax
import jax
import jax.extend
import jax.numpy as jnp
import jax_cosmo as jc

print("JAX backend:", jax.extend.backend.get_backend().platform)

from jax.experimental.ode import odeint

# Import jaxPM
from jaxpm.painting import cic_paint
from jaxpm.pm import linear_field, lpt, make_ode_fn
from jaxpm.plotting import plot_fields_single_projection
from jaxpm.utils import power_spectrum

from functools import partial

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

    # !!! NOTE: This is not the rule of this script. This is for debugging purpose !!!
    snakemake = snakemake_interactive("all", workdir="../")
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
if ipython is None:
    logging.info(f"Output file: {snakemake.output[0]}")

# %%
# Load cosmological parameters
Omega_m, Omega_b, h, sigma_8, n_s, w = utils.get_cosmo_parameters(
    config, entry="flamingo_cosmo"
)
Omega_c = Omega_m - Omega_b

# Box parameters
mesh_shape = [256, 256, 256]
box_size = [256., 256., 256.]  # in Mpc/h
snapshots = jnp.array([0.1]) # in redshift

def get_cosmo(Omega_c, Omega_b, h, n_s, sigma_8, w0):
    cosmo = jc.Planck15(
        Omega_c=Omega_c,
        Omega_b=Omega_b,
        h=h,
        n_s=n_s,
        sigma8=sigma_8,
        w0=w0
    )
    return cosmo

def generate_power_spectrum(cosmo):
    k = jnp.logspace(-4, 1, 128)
    pk = jc.power.linear_matter_power(
        cosmo,
        k
    )
    pk_fn = lambda x: jnp.interp(x.reshape([-1]), k, pk).reshape(x.shape)
    return pk_fn

# Define a function to run the simulation
@jax.jit
def run_pm(Omega_c, Omega_b, h, n_s, sigma_8, w0, snapshots, seed):
    # Get cosmology object
    cosmo = get_cosmo(Omega_c, Omega_b, h, n_s, sigma_8, w0)

    # Generate the power spectrum for initial conditions
    pk_fn = generate_power_spectrum(cosmo)

    # Create initial conditions and particles
    initial_conditions = linear_field(
        mesh_shape, box_size, pk_fn, seed=seed
    )
    particles = jnp.stack(
        jnp.meshgrid(
            *[jnp.arange(s) for s in mesh_shape]
        ),
        axis=-1
    ).reshape([-1, 3])

    # Initial displacement
    cosmo = get_cosmo(Omega_c, Omega_b, h, n_s, sigma_8, w0)
    dx, p, f = lpt(cosmo, initial_conditions, particles, a=0.1)

    # Evolve the simulation forward
    res = odeint(
        make_ode_fn(mesh_shape), [particles + dx, p], snapshots,
        cosmo,
        rtol=1e-8,
        atol=1e-8
    )

    #Return the simulation volume at requested time steps
    return initial_conditions, particles + dx, res[0]

@partial(jax.jit, static_argnames=['order'])
def run_lpt(Omega_c, Omega_b, h, n_s, sigma_8, w0, z, seed=jax.random.PRNGKey(0), order=1):
    # Get cosmology object
    cosmo = get_cosmo(Omega_c, Omega_b, h, n_s, sigma_8, w0)

    # Generate the power spectrum for initial conditions
    pk_fn = generate_power_spectrum(cosmo)

    # Create initial conditions and particles
    initial_conditions = linear_field(
        mesh_shape, box_size, pk_fn, seed=seed
    )
    particles = jnp.stack(
        jnp.meshgrid(
            *[jnp.arange(s) for s in mesh_shape]
        ),
        axis=-1
    ).reshape([-1, 3])

    # Compute the scale factor corresponding to redshift z
    a = 1.0 / (1.0 + z)

    # LPT displacement
    cosmo = get_cosmo(Omega_c, Omega_b, h, n_s, sigma_8, w0)
    dx, p, f = lpt(cosmo, initial_conditions, particles, a=a, order=order)

    return initial_conditions, particles + dx

def run_simulation(Omega_c, Omega_b, h, n_s, sigma_8, w0, seed=jax.random.PRNGKey(0), method="PM"):
    if method == "PM":
        snapshots = jnp.array([0.1, 0.5, 1.0])
        initial_conditions, _, output_particles = run_pm(
            Omega_c, Omega_b, h, n_s, sigma_8, w0, snapshots=snapshots, seed=seed
        )
        output_particles = output_particles[2]
    else:
        order = 1 if method == "ZA" else 2
        z = 0.0
        initial_conditions, output_particles = run_lpt(
            Omega_c, Omega_b, h, n_s, sigma_8, w0, z=z, seed=seed, order=order
        )
    return initial_conditions, output_particles

# %%
if ipython is not None:
    method = "PM"  # Change to "ZA" or "2LPT" to test other methods
    seed = 42
else:
    method = snakemake.wildcards.method
    seed = snakemake.params.get("seed", 42)

seed = jax.random.PRNGKey(seed)

logging.info(f"Running simulation with method: {method}")
logging.info(f"Using seed: {seed}")

# %%
# Run the simulation
initial_conditions, output_particles = run_simulation(
    Omega_c, Omega_b, h, n_s, sigma_8, w, seed=seed, method=method
)

# %%
# Perform CIC painting to get density field
density_field = cic_paint(
    jnp.zeros(mesh_shape),
    output_particles,
)
# %%
# Project along an axis (axis 0)
project_axis = 0
sum_over  = density_field.shape[0] // 8 # Number of slices to sum over
slicing = [slice(None)] * density_field.ndim
slicing[project_axis] = slice(None, sum_over)
slicing = tuple(slicing)

log_density_field = jnp.log10(density_field + 1)
projected_field = log_density_field[slicing].sum(axis=project_axis) + 1
print(projected_field.shape)
# %%
# Save the density field if in script mode
if ipython is None:
    output_path = snakemake.output[0]
    logging.info(f"Saving projected density field to {output_path}")
    np.save(output_path, projected_field)

# %%
# Compute the power spectrum of the generated density field
kavg, pk = power_spectrum(
    density_field
)

# %%
# Save the power spectrum if in script mode
if ipython is None:
    output_path_pk = snakemake.output[1]
    logging.info(f"Saving power spectrum to {output_path_pk}")
    np.save(output_path_pk, np.vstack([kavg, pk]))

# %%
