rule all_chap2:
    input:
        "figures/chap2/shear_spin_two.pdf",
        "figures/chap2/EDFN_unions.pdf",
        "figures/chap2/EDFN_unions_megacam.pdf",
        "figures/chap2/EDFN_euclid_VIS.pdf",
        "figures/chap2/EDFN_euclid.pdf",
        "figures/chap2/C_ell_derivative.pdf"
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
        "figures/chap2/EDFN_euclid.pdf",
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