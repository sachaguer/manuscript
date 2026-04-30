rule all_chap3:
    input:
        "figures/chap3/illustration_bayesian_inference.pdf"
    log:
        "logs/all_chap3.txt"

rule plot_illustration_bayesian_inference:
    output:
        "figures/chap3/illustration_bayesian_inference.pdf"
    log:
        "logs/chap3/illustration_bayesian_inference.txt"
    script:
        "scripts/plot_illustration_bayesian_inference.py"