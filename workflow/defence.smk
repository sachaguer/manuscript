rule all_defence:
    input:
        "figures/defence/random_galaxies.png",
        "figures/defence/gaussian.png",
        "figures/defence/non_gaussian.png"
    log:
        "logs/chap6/all.txt"

rule weak_lensing_simulation:
    output:
        "figures/defence/random_galaxies.png"
    log:
        "logs/defence/weak_lensing_simulation.txt"
    script:
        "scripts/weak_lensing_simulation.py"

rule gaussian_vs_non_gaussian:
    output:
        "figures/defence/gaussian.png",
        "figures/defence/non_gaussian.png"
    log:
        "logs/defence/gaussian_vs_non_gaussian.txt"
    script:
        "scripts/gaussian_vs_non_gaussian.py"
    