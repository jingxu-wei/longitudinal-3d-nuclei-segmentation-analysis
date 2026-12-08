import numpy as np
from skimage import measure
from _5_watershed.local_watershed import local_watershed

def connexe_component_division(labelled_frame, grayscale_frame, volume, v_min, new_label, previous_label, output_path, distance_type="binary", its=2, save=False):
    """
    Find the optimal number of sub-regions to split a connected component into.

    Tries splitting the component into 2..n sub-regions using the watershed
    algorithm, evaluates the mean solidity (convexity proxy) of the resulting
    regions, and returns the number that maximises it. If a split yields any
    region smaller than v_min, that split is penalised.

    Parameters
    ----------
    labelled_frame : numpy.array (int)
        Small image containing only the region (nuclei or group of nuclei) of
        interest, with a single label (1).
    grayscale_frame : numpy.array (float or int)
        Grayscale image of the same region, used by intensity-based distance
        transforms.
    volume : int
        Volume (number of voxels) of the region of interest.
    v_min : int
        Minimum acceptable volume for a single nucleus. Used both to estimate
        the upper bound n and to penalise splits producing too-small regions.
    new_label : int
        Starting label value passed through to local_watershed (for debug
        image naming only).
    previous_label : int
        Original label of the component (for debug image naming only).
    output_path : pathlib.Path
        Directory where debug images are saved (if save=True).
    distance_type : str, optional
        Distance transform to use (default: "binary"). See local_watershed.
    its : int, optional
        Number of raster-scan iterations for DTOCS/WDTOCS/DTOCS_square
        (default: 2).
    save : bool, optional
        Whether to save intermediate debug images (default: False).

    Returns
    -------
    n : int
        Optimal number of sub-regions (>= 1).
    """
    n = volume//v_min

    if n == 0 :
        n = 1

    else :
        convexities = np.zeros((n,n))

        convexities[0,0] = measure.regionprops(labelled_frame)[0].solidity
        if n > 1 :
            for i in range(2, n+1):
                treated_frame = local_watershed(labelled_frame, grayscale_frame, nb_nuclei=i, new_label=new_label, previous_label=previous_label, output_path=output_path, distance_type=distance_type, its=its, save=save)
                # if i < 6 : 
                #     viewer.add_labels(treated_frame)
                
                volumes = np.unique(treated_frame, return_counts=True)[1]
                k = len(volumes)
                
                props = measure.regionprops(treated_frame)
                if np.min(volumes) >= v_min :
                    for j in range(k-1):
                        convexities[i-1,j] = props[j].solidity
                else :
                    convexities[i-1,0] = 0.01
                        
            convexities_means = np.mean(convexities, axis=1, where=convexities>0)
            # print(convexities)
            # print(convexities_means)
            
            n = np.argmax(convexities_means) + 1
        
    # print(convexities[n-1])
    return n
