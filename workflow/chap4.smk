rule all_chap4:
    input:
        "figures/chap4/corr_tau_SP_v1.3_LFmask_8k.pdf",
        "figures/chap4/diag_cov_tau_SP_v1.3_LFmask_8k.pdf",
        "figures/chap4/contours_lq_SP_v1.3_LFmask_8k.pdf",
        "figures/chap4/xi_sys_lq_SP_v1.3_LFmask_8k.pdf",
        "figures/chap4/best_fit_SP_v1.3_LFmask_8k.pdf",
        "figures/chap4/dependency_alpha_beta_eta.pdf",
        "figures/chap4/contours_emcee_SP_v1.3_LFmask_8k.pdf",
        "figures/chap4/xi_sys_emcee_SP_v1.3_LFmask_8k.pdf",
        "figures/chap4/lq_vs_emcee_SP_v1.3_LFmask_8k.pdf",
        "figures/chap4/xi_sys_lq_vs_emcee_SP_v1.3_LFmask_8k.pdf",
        "figures/chap4/sample_new_tau.pdf",
        "figures/chap4/contours_new_tau.pdf",
        "figures/chap4/xi_sys_new_tau.pdf"
    log:
        "logs/all_chap4.txt"

rule cov_comparison:
    output:
        "figures/chap4/corr_tau_SP_v1.3_LFmask_8k.pdf",
        "figures/chap4/diag_cov_tau_SP_v1.3_LFmask_8k.pdf",
        "figures/chap4/contours_lq_SP_v1.3_LFmask_8k.pdf",
        "figures/chap4/xi_sys_lq_SP_v1.3_LFmask_8k.pdf",
        "figures/chap4/best_fit_SP_v1.3_LFmask_8k.pdf",
        "figures/chap4/dependency_alpha_beta_eta.pdf",
        "figures/chap4/contours_emcee_SP_v1.3_LFmask_8k.pdf",
        "figures/chap4/xi_sys_emcee_SP_v1.3_LFmask_8k.pdf",
        "figures/chap4/lq_vs_emcee_SP_v1.3_LFmask_8k.pdf",
        "figures/chap4/xi_sys_lq_vs_emcee_SP_v1.3_LFmask_8k.pdf",
        "figures/chap4/MCCD_vs_PSFEx_rho_stats.pdf",
        "figures/chap4/MCCD_vs_PSFEx_tau_stats.pdf",
        "figures/chap4/MCCD_vs_PSFEx_contours.pdf",
        "figures/chap4/MCCD_vs_PSFEx_xi_sys.pdf"
    log:
        "logs/chap4/cov_comparison.txt"
    script:
        "scripts/plot_cov_comparison.py"

rule shear_scalar_correlator:
    output:
        "figures/chap4/sample_new_tau.pdf",
        "figures/chap4/contours_new_tau.pdf",
        "figures/chap4/xi_sys_new_tau.pdf"
    log:
        "logs/chap4/shear_scalar_correlator.txt"
    script:
        "scripts/plot_shear_scalar_correlator.py"

rule tau_non_gaussian:
    output:
        "figures/chap4/....pdf"
    log:
        "logs/chap4/tau_non_gaussian.txt"
    script:
        "scripts/tau_non_gaussian.py"

rule MCCD_vs_PSFex:
    output:
        "figures/chap4/MCCD_vs_PSFEx_rho_stats.pdf",
        "figures/chap4/MCCD_vs_PSFEx_tau_stats.pdf",
        "figures/chap4/MCCD_vs_PSFEx_contours.pdf",
        "figures/chap4/MCCD_vs_PSFEx_xi_sys.pdf"
    log:
        "logs/chap4/MCCD_vs_PSFex.txt"
    script:
        "scripts/MCCD_vs_PSFex.py"

rule unions_analysis_choice:
    output:
        "figures/chap4/ratio_xi_plus_xi_sys.pdf",
        "figures/chap4/ratio_errorbar_xi_sys.pdf"
    log:
        "logs/chap4/unions_analysis_choice.txt"
    script:
        "scripts/unions_analysis_choice.py"