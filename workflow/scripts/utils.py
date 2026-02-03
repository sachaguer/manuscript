"""
Utils function for plotting
"""
import camb
import os

def use_tex_on_candide(conda_env_name):
    """
    A function to tric the `candide` system to plot using TeX.
    """
    os.environ["LD_LIBRARY_PATH"] = ""
    os.environ["CONDA_PREFIX"] = f"/home/guerrini/.conda/envs/{conda_env_name}"

def get_cosmo_parameters(config, entry='fiducial_cosmo'):
    """
    Extract cosmological parameters from config dict
    """
    if 'Omega_m' not in config[entry].keys():
        Omega_m = config['fiducial_cosmo']['Omega_m']
    else:
        Omega_m = config[entry]['Omega_m']
    
    if 'Omega_b' not in config[entry].keys():
        Omega_b = config['fiducial_cosmo']['Omega_b']
    else:
        Omega_b = config[entry]['Omega_b']

    if 'H_0' not in config[entry].keys():
        h = config['fiducial_cosmo']['H_0'] / 100.
    else:
        h = config[entry]['H_0'] / 100.

    if 'sigma_8' not in config[entry].keys():
        sigma_8 = config['fiducial_cosmo']['sigma_8']
    else:
        sigma_8 = config[entry]['sigma_8']

    if 'n_s' not in config[entry].keys():
        n_s = config['fiducial_cosmo']['n_s']
    else:
        n_s = config[entry]['n_s']

    if 'w' not in config[entry].keys():
        w = config['fiducial_cosmo']['w']
    else:
        w = config[entry]['w']
    
    return Omega_m, Omega_b, h, sigma_8, n_s, w

def sigma8_to_As(sigma_8, n_s, Omega_m, Omega_b, h, A_s_input=2e-9, mnu=0.06, num_massive_neutrinos=1, nnu=3.046):
    """
    Convert sigma_8 to A_s using CAMB
    """

    pars = camb.CAMBparams()
    pars.set_cosmology(
        H0=h*100,
        ombh2=Omega_b*h**2,
        omch2=(Omega_m - Omega_b)*h**2,
        mnu=mnu,
        num_massive_neutrinos=num_massive_neutrinos,
        nnu=nnu
    )
    pars.InitPower.set_params(As=A_s_input, ns=n_s)
    pars.WantTransfer = True
    pars.set_for_lmax(2500, lens_potential_accuracy=0)

    results = camb.get_results(pars)
    sigma8_camb = results.get_sigma8()

    A_s = A_s_input * (sigma_8 / sigma8_camb)**2

    return A_s

# TODO: write a function to update the parameters of the class object