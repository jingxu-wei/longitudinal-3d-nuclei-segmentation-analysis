from _5_watershed import sum_DT
from skimage import feature, segmentation
import numpy as np
import scipy.ndimage as ndimage

def local_grayscale_watershed(labelled_img, grayscale_img, nb_nuclei, new_label, previous_label, output_path, DT=sum_DT, its=2, save=False):
    """
    Apply the grayscale watershed algorithm on the given image using a
    user-supplied distance transform function.

    Parameters
    ----------
    labelled_img : numpy.array (int)
        Small image (containing only one labelled object) to apply the
        watershed algorithm on.
    grayscale_img : numpy.array (float or int)
        Small grayscale image (same region as labelled_img) used by the
        distance transform to compute intensity-weighted distances.
    nb_nuclei : int
        Target number of regions to subdivide the labelled object into.
    new_label : int
        Starting label value for the output (used only for debug image names).
    previous_label : int
        Original label of the component (used only for debug image names).
    output_path : pathlib.Path
        Directory where debug images are saved (if save=True).
    DT : callable, optional
        Distance transform function with signature DT(binary_img, grayscale_img,
        its=...). Defaults to sum_DT.
    its : int, optional
        Number of raster-scan iterations passed to DT (default: 2). Only
        meaningful for DTOCS, DTOCS_square, and WDTOCS.
    save : bool, optional
        Whether to save intermediate debug images (default: False).

    Returns
    -------
    labels : numpy.array (int)
        Labelled image with regions 1..nb_nuclei (or fewer if peaks cannot be
        found).
    """

    #struct_26 = np.ones((3, 3, 3))
    (img, nb_components) = ndimage.label(labelled_img) # connectivity

    distances = DT(img, grayscale_img, its=its)
    if save:
        #save_debug_image(distances, f"n{nb_nuclei}_previous{previous_label}_new{new_label}_distance_map", output_path / "nuclei")
        #save_2d_view(distances, f"n{nb_nuclei}_previous{previous_label}_new{new_label}_distance_map", output_path / "nuclei")
        pass
    
    n = 9
    
    coords = feature.peak_local_max(distances, min_distance=n, num_peaks=nb_nuclei)
    
    nb_peaks = len(coords)
    
    while nb_peaks < nb_nuclei and n > 4:
        n -= 1
        
        coords = feature.peak_local_max(distances, min_distance=n, num_peaks=nb_nuclei)
        
        nb_peaks = len(coords)
        
    mask = np.zeros(distances.shape, dtype=bool)
    
    mask[tuple(coords.T)] = True
    
    markers, _ = ndimage.label(mask) # connectivity
    
    labels = segmentation.watershed(-distances, markers, mask=img) # connectivity
    
    return labels