import numpy as np
import healpy as hp
import pymaster as nmt

def get_namaster_bin(lmin, lmax, b_lmax, n_ell_bins, binning_spacing, power=1/2):
    r"""Get a namaster bin object.

    Parameters
    ----------
    lmin : int
        Minimum multipole.
    lmax : int
        Maximum multipole.
    b_lmax : int
        Maximum multipole for the binning.
    binning_spacing : str
        Binning spacing. Options are 'linspace', 'logspace' or 'power'
    power : float, optional
        Power for the binning if `binning_spacing` is 'power'. Default is 1/2.

    Returns
    -------
    nmt.NmtBin
        Namaster bin object.
    """
    ells = np.arange(lmin, lmax + 1)

    if binning_spacing == "log":
        start = np.log10(lmin)
        stop = np.log10(b_lmax)
        bins_ell = np.logspace(start, stop, n_ell_bins + 1)

    elif binning_spacing == "lin":
        bins_ell = np.linspace(lmin, lmax, n_ell_bins + 1)
    elif binning_spacing == "power":
        start = np.power(lmin, power)
        end = np.power(lmax, power)
        bins_ell = np.power(np.linspace(start, end, n_ell_bins+1), 1/power)
    else:
        raise ValueError("Invalid binning spacing. Choose 'logspace', 'linspace' or 'power'.")

    # Get bandpowers
    bpws = np.digitize(ells.astype(float), bins_ell) - 1
    bpws[0] = 0
    bpws[-1] = n_ell_bins - 1

    b = nmt.NmtBin(ells=ells, bpws=bpws, lmax=b_lmax)
    return b

def get_field_and_workspace_from_map(lmax, b, mask_a, e1_map_a=None, e2_map_a=None, mask_b=None, e1_map_b=None, e2_map_b=None, pol_factor=-1):
    """
    Create a NaMaster field and workspace from the input map.
    """
    nside = hp.npix2nside(len(mask_a))
    if e1_map_a is None or e2_map_a is None:
        e1_map_a = np.zeros(hp.nside2npix(nside))
        e2_map_a = np.zeros(hp.nside2npix(nside))

    #Create NaMaster field
    field_a = nmt.NmtField(mask=mask_a, maps=[e1_map_a, pol_factor * e2_map_a], lmax=lmax)

    if mask_b is not None:
        if e1_map_b is None or e2_map_b is None:
            e1_map_b = np.zeros(hp.nside2npix(nside))
            e2_map_b = np.zeros(hp.nside2npix(nside))

        field_b = nmt.NmtField(mask=mask_b, maps=[e1_map_b, pol_factor * e2_map_b], lmax=lmax)
    else:
        field_b = field_a
    #Create NaMaster workspace
    wsp = nmt.NmtWorkspace.from_fields(field_a, field_b, b)

    return field_a, field_b, wsp

def get_field_and_workspace_from_catalog(b_lmax, b, ra_a, dec_a, e1_a, e2_a, w_a, ra_b=None, dec_b=None, e1_b=None, e2_b=None, w_b=None, pol_factor=-1):
    """
    Create a NaMaster field and workspace from the input catalog.
    """
    
    # Get field for input catalog a
    field_a = nmt.NmtFieldCatalog(
        positions=[ra_a, dec_a],
        weights=w_a,
        field=[e1_a, pol_factor * e2_a],
        lmax=b_lmax,
        lmax_mask=b_lmax,
        spin=2,
        lonlat=True
    )

    if ra_b is not None and dec_b is not None and e1_b is not None and e2_b is not None and w_b is not None:
        field_b = nmt.NmtFieldCatalog(
            positions=[ra_b, dec_b],
            weights=w_b,
            field=[e1_b, pol_factor * e2_b],
            lmax=b_lmax,
            lmax_mask=b_lmax,
            spin=2,
            lonlat=True
        )
    else:
        field_b = field_a

    wsp = nmt.NmtWorkspace.from_fields(field_a, field_b, b)
    return field_a, field_b, wsp

def compute_cl_from_field_and_workspace(field_a, field_b, wsp, b):
    """
    Compute the power spectrum from the input NaMaster field and workspace.
    """
    cl_coupled = nmt.compute_coupled_cell(field_a, field_b)
    cl_decoupled = wsp.decouple_cell(cl_coupled)

    return cl_coupled, cl_decoupled

def get_variance_map(nside, ra, dec, e1, e2, w):
    pixels = hp.ang2pix(nside, theta=np.radians(90 - dec), phi=np.radians(ra))

    unique_pix, idx, idx_rep = np.unique(pixels, return_index=True, return_inverse=True)
    variance_map = np.zeros(hp.nside2npix(nside))
    variance_map[unique_pix] = np.bincount(
        idx_rep, weights=0.5 * (e1**2 + e2**2)*w**2
    )
    return variance_map


def get_noise_bias_analytical(ra, dec, e1, e2, w, lmax, nside=1024):
    """
    Compute the analytical noise bias for shear power spectrum.
    """
    variance_map = get_variance_map(
        nside=nside,
        ra=ra,
        dec=dec,
        e1=e1,
        e2=e2,
        w=w
    )

    noise_bias = hp.nside2pixarea(nside) * np.mean(variance_map)

    noise_bias_cl = np.zeros((4, lmax))

    noise_bias_cl[0, :] = noise_bias # EE
    noise_bias_cl[3, :] = noise_bias # BB

    return noise_bias_cl

def get_pixels(ra, dec, nside):
    """
    Get the HEALPix pixel indices for given RA and Dec.
    """
    pixels = hp.ang2pix(nside, theta=np.radians(90 - dec), phi=np.radians(ra))

    unique_pix, idx, idx_rep = np.unique(pixels, return_index=True, return_inverse=True)
    return unique_pix, idx, idx_rep

def get_n_gal_map(ra, dec, w, nside, unique_pix=None, idx=None, idx_rep=None):
    """
    Compute the galaxy number density map.
    """
    npix = hp.nside2npix(nside)
    n_gal_map = np.zeros(npix)

    if unique_pix is None or idx is None or idx_rep is None:
        pixels = hp.ang2pix(nside, theta=np.radians(90 - dec), phi=np.radians(ra))
        unique_pix, idx, idx_rep = np.unique(pixels, return_index=True, return_inverse=True)

    n_gal_map[unique_pix] = np.bincount(idx_rep, weights=w)

    return n_gal_map

def get_shear_map(ra, dec, e1, e2, w, nside, unique_pix=None, idx=None, idx_rep=None):
    """
    Compute the shear maps weighted by w.
    """
    npix = hp.nside2npix(nside)
    e1_map = np.zeros(npix)
    e2_map = np.zeros(npix)

    if unique_pix is None or idx is None or idx_rep is None:
        pixels = hp.ang2pix(nside, theta=np.radians(90 - dec), phi=np.radians(ra))
        unique_pix, idx, idx_rep = np.unique(pixels, return_index=True, return_inverse=True)

    n_gal_map = np.zeros(npix)
    n_gal_map[unique_pix] = np.bincount(idx_rep, weights=w)
    non_zero = n_gal_map > 0

    e1_map[unique_pix] += np.bincount(idx_rep, weights=e1 * w)
    e2_map[unique_pix] += np.bincount(idx_rep, weights=e2 * w)

    e1_map[non_zero] /= n_gal_map[non_zero]
    e2_map[non_zero] /= n_gal_map[non_zero]

    return e1_map, e2_map