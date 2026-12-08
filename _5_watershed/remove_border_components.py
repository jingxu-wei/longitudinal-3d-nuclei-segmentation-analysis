import numpy as np
from skimage import segmentation, measure

def remove_border_components(image_bw):
    """
    Remove binary connected components that touch the image border.

    Parameters
    ----------
    image_bw : numpy.array (bool or int)
        Binary 3-D image.

    Returns
    -------
    image_without_borders : numpy.array (bool)
        Binary image with border-touching components removed.
    frac_components_removed : float
        Fraction of connected components that were removed (between 0 and 1).
    frac_volume_removed : float
        Fraction of foreground voxels that were removed (between 0 and 1).
    """
    image_without_borders = segmentation.clear_border(image_bw)

    _, n_before = measure.label(image_bw, return_num=True, connectivity=1) # connectivity
    labels_after, n_after = measure.label(image_without_borders, return_num=True, connectivity=1) # connectivity

    v_before = np.sum(image_bw > 0)
    v_after = np.sum(image_without_borders > 0)

    return image_without_borders, (n_before - n_after) / n_before, (v_before - v_after) / v_before