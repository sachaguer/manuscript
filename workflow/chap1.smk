SIMULATION_METHOD = ["PM", "ZA", "2LPT"]

rule all_chap1:
    input:
        "figures/chap1/energy_content_with_redshift.pdf",
        "figures/chap1/rho_scaling_with_a.pdf",
        "figures/chap1/power_spectrum_eulerian_pt.pdf",
        "figures/chap1/pm_simulation_vs_lpt.pdf",
        "figures/chap1/transfer_function_and_growth.pdf",
        "figures/chap1/pm_simulation_vs_lpt_power_spectrum.pdf"
        "figures/chap1/non_linear_power_spectrum.pdf",
        "figures/chap1/hydro_dmo_ratio_flamingo.pdf",
        "figures/chap1/S8_tension.pdf"
    log:
        "logs/all_chap1.txt"

rule energy_content_with_redshift:
    output:
        "figures/chap1/energy_content_with_redshift.pdf"
    log:
        "logs/chap1/energy_content_with_redshift.txt"
    script:
        "scripts/plot_energy_content_with_redshift.py"

rule rho_scaling_with_a:
    input:
        baryon_image="data/images/baryons.webp",
        dark_matter_image="data/images/dark_matter.webp",
        dark_energy_image="data/images/dark_energy.jpg",
        radiation_image="data/images/radiations.jpeg"
    output:
        "figures/chap1/rho_scaling_with_a.pdf"
    log:
        "logs/chap1/rho_scaling_with_a.txt"
    script:
        "scripts/plot_rho_scaling_with_a.py"

rule power_spectrum_eulerian_pt:
    input:
        flamingo="data/Flamingo/Planck_DMO.hdf5",
        horizon="data/Horizon/Hz-DM_powerspec.out.txt"
    output:
        "figures/chap1/power_spectrum_eulerian_pt.pdf"
    params:
        simulation="Flamingo"
    log:
        "logs/chap1/power_spectrum_eulerian_pt.txt"
    script:
        "scripts/plot_power_spectrum_eulerian_pt.py"

rule transfer_function_and_growth:
    output:
        "figures/chap1/transfer_function_and_growth.pdf"
    log:
        "logs/chap1/transfer_function_and_growth.txt"
    script:
        "scripts/plot_transfer_function_and_growth.py"

rule non_linear_power_spectrum:
    input:
        flamingo="data/Flamingo/Planck_DMO.hdf5",
    output:
        "figures/chap1/non_linear_power_spectrum.pdf"
    log:
        "logs/chap1/non_linear_power_spectrum.txt"
    script:
        "scripts/plot_non_linear_power_spectrum.py"

rule hydro_dmo_ratio_flamingo:
    input:
        flamingo_hydro="data/Flamingo/Planck.hdf5",
        flamingo_dmo="data/Flamingo/Planck_DMO.hdf5"
    output:
        "figures/chap1/hydro_dmo_ratio_flamingo.pdf"
    log:
        "logs/chap1/hydro_dmo_ratio_flamingo.txt"
    script:
        "scripts/plot_hydro_dmo_ratio_flamingo.py"

rule compute_pm_or_lpt:
    resources:
	    gpu=1
    output:
        "data/{method}/density_projection_output.npy",
        "data/{method}/power_spectrum.npy"
    log:
        "logs/compute_{method}.txt"
    script:
        "scripts/compute_pm_or_lpt.py"
    

rule pm_simulation_vs_lpt:
    input:
        pm="data/PM/density_projection_output.npy",
        za="data/ZA/density_projection_output.npy",
        lpt="data/2LPT/density_projection_output.npy",
        pm_ps="data/PM/power_spectrum.npy",
        za_ps="data/ZA/power_spectrum.npy",
        lpt_ps="data/2LPT/power_spectrum.npy",
        flamingo="data/Flamingo/Planck_DMO.hdf5",
    output:
        sim="figures/chap1/pm_simulation_vs_lpt.pdf",
        ps="figures/chap1/pm_simulation_vs_lpt_power_spectrum.pdf"
    log:
        "logs/chap1/pm_simulation_vs_lpt.txt"
    script:
        "scripts/plot_pm_simulation_vs_lpt.py"

rule S8_tension:
    input:
        chain_folder="data/chains/"
    output:
        "figures/chap1/S8_tension.pdf"
    log:
        "logs/chap1/S8_tension.txt"
    script:
        "scripts/plot_S8_tension.py"

rule test_gpu:
    resources:
        gpu=1
    output:
        "logs/gpu_test.txt"
    shell:
        r"""
python - <<'EOF'
import jax
import jax.numpy as jnp
print(jax.devices())
x = jnp.ones((4096,4096))
y = x @ x
print(y.device)
EOF
"""