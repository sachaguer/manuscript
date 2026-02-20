rule all_chap2:
    input:
        "figures/chap2/shear_spin_two.pdf"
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