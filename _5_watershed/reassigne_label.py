import numpy as np
from skimage import measure
from _5_watershed import local_watershed, connexe_component_division

def reassigne_label(frame, grayscale_frame, n, new_label, previous_label, output_path, distance_type, deep, its=2, save=False):
    """
    Assign sequential global labels to all nuclei in a cropped frame.

    If n == 1 the single component keeps one new label. If n > 1 the frame is
    first split by a local watershed (producing n sub-regions). When deep=True,
    any sub-region whose volume exceeds 3000 voxels is recursively split again
    with a second local watershed. All resulting sub-regions receive unique,
    sequentially numbered labels starting from new_label.

    Parameters
    ----------
    frame : numpy.array (int)
        Small image containing one labelled connected component (label == 1).
    grayscale_frame : numpy.array (float or int)
        Grayscale image of the same region, used by intensity-based distance
        transforms.
    n : int
        Number of sub-regions determined by connexe_component_division for
        the first watershed pass.
    new_label : int
        First global label to assign; subsequent nuclei receive new_label+1,
        new_label+2, etc.
    previous_label : int
        Original label of this component in the global image (used only for
        debug image names).
    output_path : pathlib.Path
        Directory where debug images are saved (if save=True).
    distance_type : str
        Distance transform to use. See local_watershed for accepted values.
    deep : bool
        If True, large sub-regions (> 3000 voxels) are further split with a
        second watershed pass.
    its : int, optional
        Number of raster-scan iterations for DTOCS/WDTOCS/DTOCS_square
        (default: 2).
    save : bool, optional
        Whether to save intermediate debug images (default: False).

    Returns
    -------
    resulting_frame : numpy.array (int)
        Frame with all nuclei assigned their new global labels.
    new_label : int
        Next available global label after processing this frame.
    """
    if n == 1 :
        resulting_frame = np.copy(frame)
        
        resulting_frame[resulting_frame==1] = new_label
        # print("1", new_label)
        if save:
            #save_debug_image(resulting_frame, f"n1_previous{previous_label}_new{new_label}", output_path / "nuclei")
            #save_2d_view(resulting_frame, f"n1_previous{previous_label}_new{new_label}", output_path / "nuclei", labels=True, zoom=3)
            pass
        new_label += 1
        
    elif n > 1 :
        if save:
            #save_debug_image(frame, f"n{n}_previous{previous_label}_new{new_label}_0before_local_watershed", output_path / "nuclei")
            #save_2d_view(frame, f"n{n}_previous{previous_label}_new{new_label}_0before_local_watershed", output_path / "nuclei", labels=True, zoom=3)
            pass

        treated_frame = local_watershed(frame, grayscale_frame, nb_nuclei=n, new_label=new_label, previous_label=previous_label, output_path=output_path, distance_type=distance_type, its=its, save=save)
        if save:
            #save_debug_image(treated_frame, f"n{n}_previous{previous_label}_new{new_label}_1after_local_watershed", output_path / "nuclei")
            #save_2d_view(treated_frame, f"n{n}_previous{previous_label}_new{new_label}_1after_local_watershed", output_path / "nuclei", labels=True, zoom=3)
            pass

        resulting_frame = np.copy(treated_frame)

        if deep:

            labels, volumes = np.unique(treated_frame, return_counts=True)

            for k in range(1, min(n+1, len(labels))):
                if volumes[k] > 3000 :
                    if save:
                        #save_debug_image(util.img_as_ubyte(treated_frame==k), f"n{n}_previous{previous_label}_new{new_label}_2big_nucleus_component{k}_before_local_watershed", output_path / "nuclei")
                        #save_2d_view(util.img_as_ubyte(treated_frame==k), f"n{n}_previous{previous_label}_new{new_label}_2big_nucleus_component{k}_before_local_watershed", output_path / "nuclei", labels=True, zoom=3)
                        pass

                    big_nucleus = measure.label(treated_frame == k, connectivity=1) # connectivity

                    n1 = connexe_component_division(big_nucleus, grayscale_frame, volumes[k], 1200, new_label, previous_label, output_path, distance_type, its=its, save=True)

                    treated_nucleus = local_watershed(big_nucleus, grayscale_frame, nb_nuclei=n1, new_label=new_label, previous_label=previous_label, output_path=output_path, distance_type=distance_type, its=its, save=True)
                    if save:
                        #save_debug_image(treated_nucleus, f"n{n}_previous{previous_label}_new{new_label}_3big_nucleus_component{k}_after_local_watershed_n1_{n1}", output_path / "nuclei")
                        #save_2d_view(treated_nucleus, f"n{n}_previous{previous_label}_new{new_label}_3big_nucleus_component{k}_after_local_watershed_n1_{n1}", output_path / "nuclei", labels=True, zoom=3)
                        pass

                    # BUG FIX: clear the big nucleus region first so that voxels not
                    # covered by any sub-component (treated_nucleus == 0) don't retain
                    # the stale label k in resulting_frame.
                    resulting_frame[treated_frame == k] = 0

                    for p in range(1, min(n1+1, len(np.unique(treated_nucleus)))):
                        resulting_frame[treated_nucleus==p] = new_label
                        new_label += 1

                else :
                    resulting_frame[treated_frame==k] = new_label
                    new_label += 1

                if save:
                    #save_debug_image(resulting_frame, f"n{n}_previous{previous_label}_new{new_label}_final_reassigne_label", output_path / "nuclei")
                    #save_2d_view(resulting_frame, f"n{n}_previous{previous_label}_new{new_label}_final_reassigne_label", output_path / "nuclei", labels=True, zoom=3)
                    pass

        else:
            labels, volumes = np.unique(treated_frame, return_counts=True)
            for k in range(1, min(n+1, len(labels))):
                resulting_frame[treated_frame==k] = new_label
                new_label += 1
            if save:
                #save_debug_image(resulting_frame, f"n{n}_previous{previous_label}_new{new_label}_final_reassigne_label", output_path / "nuclei")
                #save_2d_view(resulting_frame, f"n{n}_previous{previous_label}_new{new_label}_final_reassigne_label", output_path / "nuclei", labels=True, zoom=3)
                pass


    return resulting_frame, new_label