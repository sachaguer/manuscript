rule all_chap6:
    input:
        "figures/chap6/shear_map_full_sky_e1.pdf",
        "figures/chap6/kappa_pdf_comparison.pdf",
        "figures/chap6/kappa_pdf_residuals.pdf"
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