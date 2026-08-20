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
        "figures/chap4/MCCD_vs_PSFEx_xi_sys.pdf",
        "figures/chap4/euclid_psf_diagnostics_contours.pdf",
        "figures/chap4/euclid_psf_diagnostics_best_fit.pdf",
        "figures/chap4/euclid_psf_diagnostics_xi_sys.pdf",
        "figures/chap4/euclid_psf_diagnostics_cosebis_sys.pdf"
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

rule unions_3500_non_gaussian:
    output:
        "figures/chap4/....pdf"
    log:
        "logs/chap4/unions_3500_non_gaussian.txt"
    script:
        "scripts/unions_3500_non_gaussian.py"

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

rule euclid_TR1_psf_diagnostics:
    input:
        theta="data/euclid/theta_LensMC_with_camera.npy",
        rho="data/euclid/rho_mean_LensMC_with_camera.npy",
        tau="data/euclid/tau_mean_LensMC_with_camera.npy",
        tau_corrected="data/euclid/tau_mean_LensMC_Corrected_with_camera.npy",
        cov_rho="data/euclid/cov_rho_LensMC_with_camera.npy",
        cov_tau="data/euclid/cov_tau_LensMC_with_camera.npy",
        cov_tau_corrected="data/euclid/cov_tau_LensMC_Corrected_with_camera.npy",
        theta_fine="data/euclid/theta_fine.npy",
        rho_0="data/euclid/rho_stats_rho_0.npy",
        rho_1="data/euclid/rho_stats_rho_1.npy",
        rho_2="data/euclid/rho_stats_rho_2.npy",
        rho_3="data/euclid/rho_stats_rho_3.npy",
        rho_4="data/euclid/rho_stats_rho_4.npy",
        rho_5="data/euclid/rho_stats_rho_5.npy",
        rho_6="data/euclid/rho_stats_rho_6.npy",
        rho_7="data/euclid/rho_stats_rho_7.npy",
        rho_8="data/euclid/rho_stats_rho_8.npy",
        rho_9="data/euclid/rho_stats_rho_9.npy",
        cosebis_rho_0="data/euclid/cosebis_results_LensMC_finely_binned_rho_0.pkl",
        cosebis_rho_1="data/euclid/cosebis_results_LensMC_finely_binned_rho_1.pkl",
        cosebis_rho_2="data/euclid/cosebis_results_LensMC_finely_binned_rho_2.pkl",
        cosebis_rho_3="data/euclid/cosebis_results_LensMC_finely_binned_rho_3.pkl",
        cosebis_rho_4="data/euclid/cosebis_results_LensMC_finely_binned_rho_4.pkl",
        cosebis_rho_5="data/euclid/cosebis_results_LensMC_finely_binned_rho_5.pkl",
        cosebis_rho_6="data/euclid/cosebis_results_LensMC_finely_binned_rho_6.pkl",
        cosebis_rho_7="data/euclid/cosebis_results_LensMC_finely_binned_rho_7.pkl",
        cosebis_rho_8="data/euclid/cosebis_results_LensMC_finely_binned_rho_8.pkl",
        cosebis_rho_9="data/euclid/cosebis_results_LensMC_finely_binned_rho_9.pkl",
    output:
        "figures/chap4/euclid_psf_diagnostics_contours.pdf",
        "figures/chap4/euclid_psf_diagnostics_best_fit.pdf",
        "figures/chap4/euclid_psf_diagnostics_xi_sys.pdf",
        "figures/chap4/euclid_psf_diagnostics_cosebis_sys.pdf"
    log:
        "logs/chap4/euclid_TR1_psf_diagnostics.txt"
    script:
        "scripts/euclid_TR1_psf_diagnostics.py"
