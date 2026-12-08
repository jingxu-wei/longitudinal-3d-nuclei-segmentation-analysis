from scipy import ndimage
from utiles import save_2d_view
from skimage import feature, segmentation
import numpy as np
def local_binary_watershed(labelled_img, nb_nuclei, new_label, previous_label, output_path, save=False):
    """
    Split a single labelled component into sub-regions using binary watershed.

    The Euclidean distance transform of the binary mask is computed, then
    nb_nuclei peaks are found as markers for the watershed. If fewer than
    nb_nuclei peaks are found at the default min_distance=9, the parameter is
    progressively reduced down to 4.

    Parameters
    ----------
    labelled_img : numpy.array (int)
        Small image containing exactly one labelled connected component
        (label == 1).
    nb_nuclei : int
        Target number of sub-regions to split the component into.
    new_label : int
        Starting global label (used only for debug image naming).
    previous_label : int
        Original label of this component (used only for debug image naming).
    output_path : pathlib.Path
        Directory where debug images are saved (if save=True).
    save : bool, optional
        Whether to save the distance map as a debug image (default: False).

    Returns
    -------
    labels : numpy.array (int)
        Labelled image with sub-regions numbered from 1.
    """
    
    # struct_26 = np.ones((3, 3, 3))
    (img, nb_components) = ndimage.label(labelled_img) # connectivity
    
    distances = ndimage.distance_transform_edt(img)
    if save:
    #    save_debug_image(distances, f"n{nb_nuclei}_previous{previous_label}_new{new_label}_distance_map", output_path / "nuclei")
        save_2d_view(distances, f"n{nb_nuclei}_previous{previous_label}_new{new_label}_distance_map", output_path / "nuclei", zoom=3)
    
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