from _5_watershed import local_grayscale_watershed,sum_DT
from _5_watershed import local_binary_watershed
def local_watershed(labelled_img, grayscale_img, nb_nuclei, new_label, previous_label, output_path, distance_type, its=2, save=False):
    """
    Apply the watershed algorithm on a single connected component.

    Dispatches to either a binary euclidean watershed or a grayscale
    intensity-weighted watershed depending on distance_type.

    Parameters
    ----------
    labelled_img : numpy.array (int)
        Small image containing exactly one labelled object.
    grayscale_img : numpy.array (float or int)
        Grayscale image of the same region, used by intensity-based distance
        transforms.
    nb_nuclei : int
        Target number of sub-regions to split the component into.
    new_label : int
        Starting label value (used only for debug image names).
    previous_label : int
        Original label of the component (used only for debug image names).
    output_path : pathlib.Path
        Directory where debug images are saved (if save=True).
    distance_type : str
        Distance transform to use. One of: "binary", "sum", "WDTOCS", "DTOCS",
        "DTOCS_square".
    its : int, optional
        Number of raster-scan iterations for DTOCS/WDTOCS/DTOCS_square
        (default: 2).
    save : bool, optional
        Whether to save intermediate debug images (default: False).

    Returns
    -------
    labels : numpy.array (int)
        Labelled image with sub-regions numbered from 1.
    """
    if distance_type == "binary":
        return local_binary_watershed(labelled_img, nb_nuclei, new_label, previous_label, output_path, save=save)
    if distance_type == "sum":
        return local_grayscale_watershed(labelled_img, grayscale_img, nb_nuclei, new_label=new_label, previous_label=previous_label, output_path=output_path, DT=sum_DT, its=its, save=save)
    #elif distance_type == "WDTOCS":
    #    return local_grayscale_watershed(labelled_img, grayscale_img, nb_nuclei, new_label=new_label, previous_label=previous_label, output_path=output_path, DT=WDTOCS, its=its, save=save)
    #elif distance_type == "DTOCS":
    #    return local_grayscale_watershed(labelled_img, grayscale_img, nb_nuclei, new_label=new_label, previous_label=previous_label, output_path=output_path, DT=DTOCS, its=its, save=save)
    #elif distance_type == "DTOCS_square":
    #    return local_grayscale_watershed(labelled_img, grayscale_img, nb_nuclei, new_label=new_label, previous_label=previous_label, output_path=output_path, DT=DTOCS_square, its=its, save=save)
    #else:
    #    logger.critical(f"In local_watershed: distance_type {distance_type} does not exist. Must be 'binary', 'sum', 'WDTOCS', 'DTOCS', or 'DTOCS_square'.")
        sys.exit(1)