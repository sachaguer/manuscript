rule all_chap6:
    input:
        "figures/chap6/shear_map_full_sky_e1.pdf",
        "figures/chap6/kappa_pdf_comparison.pdf",
        "figures/chap6/kappa_pdf_residuals.pdf",
        "figures/chap6/power_spectrum_validation.pdf",
        "figures/chap6/gowerstreet_ia_validation.pdf",
        "figures/chap6/jaxili_vs_sbi_two_moons.pdf",
        "figures/chap6/jaxili_npe_nle_two_moons.pdf",
        "figures/chap6/jaxili_npe_tarp_coverage_two_moons.pdf",
        "figures/chap6/jaxili_bbks_contraints.pdf",
        "figures/chap6/observation_bbks_toy_model.pdf",
        "figures/chap6/glass_vs_brt.pdf"
    log:
        "logs/chap6/all.txt"

rule unions_forward_model_validation:
    output:
        "figures/chap6/shear_map_full_sky_e1.pdf",
        "figures/chap6/kappa_pdf_comparison.pdf",
        "figures/chap6/kappa_pdf_residuals.pdf"
    log:
        "logs/chap6/unions_forward_model_validation.txt"
    script:
        "scripts/unions_forward_model_validation.py"

rule unions_fm_power_spectrum_validation:
    output:
        "figures/chap6/power_spectrum_validation.pdf"
    log:
        "logs/chap6/unions_fm_power_spectrum_validation.txt"
    script:
        "scripts/plot_unions_fm_power_spectrum_validation.py"

rule unions_forward_model_ia_validation:
    output:
        "figures/chap6/gowerstreet_ia_validation.pdf"
    log:
        "logs/chap6/unions_forward_model_ia_validation.txt"
    script:
        "scripts/unions_forward_model_ia_validation.py"

rule unions_forward_model_data_augmentation:
    output:
        "figures/chap6/unions_forward_model_footprint_rotation.pdf"
    log:
        "logs/chap6/unions_forward_model_data_augmentation.txt"
    script:
        "scripts/unions_forward_model_data_augmentation.py"

rule jaxili_two_moons:
    output:
        "figures/chap6/jaxili_two_moons.pdf"
    log:
        "logs/chap6/jaxili_two_moons.txt"
    script:
        "scripts/jaxili_two_moons.py"

rule jaxili_bbks_cosmo:
    output:
        "figures/chap6/jaxili_bbks_contraints.pdf"
    log:
        "logs/chap6/jaxili_bbks_cosmo.txt"
    script:
        "scripts/jaxili_bbks_cosmo.py"

rule plot_observation_bbks_toy_model:
    input:
        data="data/jaxili/data.npy",
        groundtruth="data/jaxili/groundtruth_delta.npy",
        mask="data/jaxili/mask.npy",
        noise="data/jaxili/noise.npy"
    output:
        "figures/chap6/observation_bbks_toy_model.pdf"
    log:
        "logs/chap6/observation_bbks_toy_model.txt"
    script:
        "scripts/plot_observation_bbks_model.py"

rule plot_glass_vs_brt:
    input:
        glass="data/UNIONS_forward_model/cl_ray_trace_glass.npy",
        brt="data/UNIONS_forward_model/cl_ray_trace_brt.npy"
    output:
        "figures/chap6/glass_vs_brt.pdf"
    log:
        "logs/chap6/glass_vs_brt.txt"
    script:
        "scripts/plot_glass_vs_brt.py"
    