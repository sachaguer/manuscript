"""
Utils function for plotting
"""
import numpy as np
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

    if 'H_0' not in config[entry].keys():
        h = config['fiducial_cosmo']['H_0'] / 100.
    else:
        h = config[entry]['H_0'] / 100.
    
    if 'Omega_b' not in config[entry].keys():
        Omega_b = config['fiducial_cosmo']['Omega_b'] / h**2
    else:
        Omega_b = config[entry]['Omega_b'] / h**2 if entry == 'fiducial_cosmo' else config[entry]['Omega_b']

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

def make_paramnames_file(root, chain_path, experiment_chain_config):
    """
    Create a paramnames file for getdist from the config of the experiment chains.
    """
    if experiment_chain_config["already_getdist_format"]:
        print("The chains are already in getdist format, no need to create paramnames file.")
        return
    else:
        chain_folder = os.path.join(chain_path, experiment_chain_config["chain_folder"])
        with open(os.path.join(chain_folder, experiment_chain_config["chain_path"]), "r") as file:
            params = file.readline()[1:].split('\t')[:-4]
            file.close()

        with open(os.path.join(chain_folder, 'getdist_{}.paramnames'.format(root)), "w") as file:
            for i in range(len(params)):
                if len(params[i].split('--')) > 1:
                    file.write(params[i].split('--')[1] + '\n')
                else:
                    file.write(params[i].split('--')[0] + '\n')
            file.close()
        
        print(f"Paramnames file created at {os.path.join(chain_folder, 'getdist_{}.paramnames'.format(root))}")

        samples = np.loadtxt(os.path.join(chain_folder, experiment_chain_config["chain_path"]))
        samples = np.column_stack((samples[:,-1],samples[:,-3],samples[:,0:-4]))
        np.savetxt(os.path.join(chain_folder, 'getdist_{}.txt'.format(root)), samples)
        return
    
def read_chain(g, root, chain_path, experiment_chain_config, smooth_scale_1D=0.5, smooth_scale_2D=0.5):
    """
    Read the chain for a given experiment and return a getdist MCSamples object.
    """
    chain_folder = os.path.join(chain_path, experiment_chain_config["chain_folder"])
    chain_file = os.path.abspath(os.path.join(chain_folder, 'getdist_{}'.format(root)))
    
    chain = g.samples_for_root(chain_file,
                               cache=False,
                               settings={'ignore_rows':0,
                                         'smooth_scale_2D':smooth_scale_2D,
                                         'smooth_scale_1D':smooth_scale_1D})

    return chain


def adjust_paramname_chain(chain, current_name, target_name, label):
    """
    Adjusts the parameter name and label in a GetDist chain.
    """
    param_names = chain.getParamNames()
    par = param_names.parWithName(current_name)

    par.label = label
    par.name = target_name

    chain.setParamNames(param_names)

    p = chain.paramNames.parWithName(target_name)

def derive_parameter_S8(chain):
    """
    Derives the S_8 parameter from Omega_m and Sigma_8 in a GetDist chain.
    S_8 = Sigma_8 * (Omega_m / 0.3) ** 0.5
    """
    omega_m = chain.getParams().OMEGA_M
    sigma_8 = chain.getParams().SIGMA_8

    s_8 = sigma_8 * (omega_m / 0.3) ** 0.5

    chain.addDerived(s_8, name='S_8', label=r'S_8')

    p = chain.paramNames.parWithName('S_8')

    return chain

def derive_parameter_Om(chain):
    """
    Derives the Omega_m parameter from omch2 and h0 in a GetDist chain.
    """
    omch2 = chain.getParams().omch2
    h0 = chain.getParams().h0

    omega_m = omch2 / (h0 / 100) ** 2

    chain.addDerived(omega_m, name='OMEGA_M', label=r'\Omega_{\rm m}')

    
    p = chain.paramNames.parWithName('OMEGA_M')

    return chain

def get_sigma_tension(mean1, low1, high1, mean2, low2, high2):
    sigma1 = 0.5 * (high1 + low1)
    sigma2 = 0.5 * (high2 + low2)
    delta_mean = np.abs(mean1 - mean2)
    sigma_tension = delta_mean / np.sqrt(sigma1**2 + sigma2**2)
    sign = 1 if mean1 > mean2 else -1
    return sigma_tension * sign
