rule all_defence:
    input:
        "figures/defence/random_galaxies.png"
    log:
        "logs/chap6/all.txt"

rule weak_lensing_simulation:
    output:
        "figures/defence/random_galaxies.png"
    log:
        "logs/defence/weak_lensing_simulation.txt"
    script:
        "scripts/weak_lensing_simulation.py"
    