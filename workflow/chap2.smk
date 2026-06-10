rule all_chap2:
    input:
        "figures/chap2/shear_spin_two.pdf",
        "figures/chap2/EDFN_unions.pdf",
        "figures/chap2/EDFN_unions_megacam.pdf",
        "figures/chap2/EDFN_euclid_VIS.pdf",
        "figures/chap2/EDFN_euclid.pdf",
        "figures/chap2/C_ell_derivative.pdf",
        "figures/chap2/B_mode_experiment.pdf",
        "figures/chap2/c_ell_systematics.pdf",
        "figures/chap2/wl_survey_footprint.pdf"
    log:
        "logs/all_chap2.txt"

rule shear_spin_two:
    output:
        "figures/chap2/shear_spin_two.pdf"
    log:
        "logs/chap2/shear_spin_two.txt"
    params:
        colorbar="...",
        e1=0.5,
        e2=0.,
        n_ellipse=12
    script:
        "scripts/plot_shear_spin_two.py"

rule image_unions_vs_euclid:
    output:
        "figures/chap2/EDFN_unions.pdf",
        "figures/chap2/EDFN_unions_megacam.pdf",
        "figures/chap2/EDFN_euclid_VIS.pdf",
        "figures/chap2/EDFN_euclid.pdf"
    log:
        "logs/chap2/image_unions_vs_euclid.txt"
    script:
        "scripts/plot_image_unions_vs_euclid.py"

rule c_ell_derivative:
    output:
        "figures/chap2/C_ell_derivative.pdf"
    log:
        "logs/chap2/C_ell_derivative.txt"
    script:
        "scripts/plot_C_ell_derivative.py"
rule B_mode_estimation:
    output:
        "data/B_modes/pseudo_cl_DESY3.fits",
        "data/B_modes/pseudo_cl_KiDS-1000.fits",
        "data/B_modes/pseudo_cl_HSCY3.fits",
        "data/B_modes/pseudo_cl_GLASS_mock.fits",
        "data/B_modes/pseudo_cl_covariance_DESY3.fits",
        "data/B_modes/pseudo_cl_covariance_KiDS-1000.fits",
        "data/B_modes/pseudo_cl_covariance_HSCY3.fits",
        "data/B_modes/pseudo_cl_covariance_GLASS_mock.fits",
        "data/B_modes/pure_EB_correlation_DESY3.pkl",
        "data/B_modes/pure_EB_correlation_KiDS-1000.pkl",
        "data/B_modes/pure_EB_correlation_HSCY3.pkl",
        "data/B_modes/pure_EB_correlation_GLASS_mock.pkl",
        "data/B_modes/cosebis_DESY3.pkl",
        "data/B_modes/cosebis_KiDS-1000.pkl",
        "data/B_modes/cosebis_HSCY3.pkl",
        "data/B_modes/cosebis_GLASS_mock.pkl"
    log:
        "logs/chap2/B_mode_estimation.txt"
    script:
        "scripts/estimate_B_modes.py"

rule plot_B_mode_experiment:
    input:
        cl_des="data/B_modes/pseudo_cl_DESY3.fits",
        cl_kids="data/B_modes/pseudo_cl_KiDS-1000.fits",
        cl_hsc="data/B_modes/pseudo_cl_HSCY3.fits",
        cl_glass="data/B_modes/pseudo_cl_GLASS_mock.fits",
        cov_cl_des="data/B_modes/pseudo_cl_covariance_DESY3.fits",
        cov_cl_kids="data/B_modes/pseudo_cl_covariance_KiDS-1000.fits",
        cov_cl_hsc="data/B_modes/pseudo_cl_covariance_HSCY3.fits",
        cov_cl_glass="data/B_modes/pseudo_cl_covariance_GLASS_mock.fits",
        pure_eb_des="data/B_modes/pure_EB_correlation_DESY3.pkl",
        pure_eb_kids="data/B_modes/pure_EB_correlation_KiDS-1000.pkl",
        pure_eb_hsc="data/B_modes/pure_EB_correlation_HSCY3.pkl",
        pure_eb_glass="data/B_modes/pure_EB_correlation_GLASS_mock.pkl",
        cosebis_des="data/B_modes/cosebis_DESY3.pkl",
        cosebis_kids="data/B_modes/cosebis_KiDS-1000.pkl",
        cosebis_hsc="data/B_modes/cosebis_HSCY3.pkl",
        cosebis_glass="data/B_modes/cosebis_GLASS_mock.pkl"
    output:
        "figures/chap2/B_mode_experiment.pdf"
    log:
        "logs/chap2/plot_B_mode_experiment.txt"
    script:
        "scripts/plot_b_modes_experiments.py"

rule plot_c_ell_systematics:
    output:
        "figures/chap2/c_ell_systematics.pdf"
    log:
        "logs/chap2/plot_c_ell_systematics.txt"
    params:
        mnu=0.06,
        log_T_AGN_fid=7.8,
        c=1e-4,
        m=2e-2,
        a_ia=1.0
    script:
        "scripts/plot_c_ell_systematics.py"

rule plot_wl_survey_footprint:
    output:
        "figures/chap2/wl_survey_footprint.pdf"
    log:
        "logs/chap2/plot_wl_survey_footprint.txt"
    script:
        "scripts/plot_wl_survey_footprint.py"