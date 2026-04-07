version = 'SP_v1.3_LFmask_8k'

rule all_chap4:
    input:
        "figures/chap4/shear_spin_two.pdf"
    log:
        "logs/all_chap4.txt"

rule cov_comparison:
    output:
        "figures/chap4/corr_tau_{version}.pdf"
    log:
        "logs/chap4/cov_comparison.txt"
    script:
        "scripts/plot_cov_comparison.py"