# --- Shared re-segmentation logic (used by pass 2 and all later iterative passes) ---
from tqdm import tqdm
from skimage import morphology
from _5_watershed import crop_nucleus,connexe_component_division, reassigne_label
from scipy import ndimage
import numpy as np


def resegment_pass(source_img, target_img, labels, volumes, v_min, output_dir,distance_type, new_label, nucleus_real, method='otsu'):
    """
    Re-segment a list of components using kmeans binarization on the raw
    grayscale image, then either a simple connected-components split or a
    watershed split.
 
    Parameters
    ----------
    source_img : numpy.array (int)
        Labelled image used to crop each component out (pass 2 uses the
        original labelled_img; later passes use the current final_labelled_img).
    target_img : numpy.array (int)
        Labelled image that gets modified in place (always final_labelled_img).
    labels : array-like of int
        Labels to re-segment.
    volumes : array-like of int
        Volumes corresponding to `labels` (same order).
    v_min : int
        Minimum acceptable sub-region volume.
    output_dir : str
        Directory where per-label debug images are saved.
    distance_type : str
        Distance type passed to connexe_component_division / reassigne_label.
    new_label : int
        Next available label value to assign to newly split regions.
 
    Returns
    -------
    recovered_labels, recovered_volumes : list, list
    still_skipped_labels, still_skipped_volumes : list, list
    new_label : int
        Updated next available label value.
    """
    from utiles.binary import binary
    recovered_labels, recovered_volumes = [], []
    still_skipped_labels, still_skipped_volumes = [], []
 
    for p, vol in tqdm(list(zip(labels, volumes)), desc=f"Re-segmenting ({output_dir})"):
 
        frame, raw_grayscale_frame, indexes = crop_nucleus(source_img, nucleus_real, p)
        z0, y0, x0 = indexes
        label_dir = output_dir + f"/label_{p}"
 
        ##save_2d_view(raw_grayscale_frame, f"label{p}_raw_crop", label_dir, labels=False, axes=True)
        ##save_2d_view(frame, f"label{p}_original_merged", label_dir, labels=True, axes=True)
 
        binary_local = binary(raw_grayscale_frame, method=method)
        binary_local = binary_local & (frame > 0)
        binary_local = morphology.remove_small_objects(binary_local, min_size=v_min)
        ##save_2d_view(binary_local, f"label{p}_binarzation_original", label_dir, labels=False, axes=True)
 
        sub_labelled, n_components = ndimage.label(binary_local)
        sub_volumes = ndimage.sum(binary_local, sub_labelled, index=range(1, n_components + 1))
 
        core_shape_z, core_shape_y, core_shape_x = frame[5:-5, 5:-5, 5:-5].shape
        original_region = target_img[z0:z0+core_shape_z, y0:y0+core_shape_y, x0:x0+core_shape_x].copy()
 
        # No-op for labels not yet in target_img (e.g. pass 2's skipped_labels);
        # actually clears the old region for labels already present (later passes).
        target_img[target_img == p] = 0
 
        if n_components > 1 and np.all(np.array(sub_volumes) >= v_min):
            ##save_2d_view(sub_labelled, f"label{p}_split_result_threshold", label_dir, labels=True, axes=True)
 
            core = sub_labelled[5:-5, 5:-5, 5:-5]
            zc, yc, xc = core.shape
            m = core > 0
            target = target_img[z0:z0+zc, y0:y0+yc, x0:x0+xc]
            target[m] = core[m] + new_label - 1
            new_label += n_components
 
            recovered_labels.append(p)
            recovered_volumes.append(vol)
            continue
 
        frame_for_watershed = binary_local.astype(int)
 
        try:
            n = connexe_component_division(frame_for_watershed, raw_grayscale_frame, vol, v_min=v_min,
                                            new_label=1, previous_label=p, output_path=None,
                                            distance_type=distance_type, its=2, save=None)
            treated_frame, new_label = reassigne_label(frame_for_watershed, raw_grayscale_frame, n, new_label, p,
                                                         output_path=None, distance_type=distance_type,
                                                         deep=True, its=2, save=False)
        except Exception as e:
            print(f"Component {p} (volume={vol}) failed: {e}")
            m_restore = original_region > 0
            target = target_img[z0:z0+core_shape_z, y0:y0+core_shape_y, x0:x0+core_shape_x]
            target[m_restore] = original_region[m_restore]
            still_skipped_labels.append(p)
            still_skipped_volumes.append(vol)
            continue
 
        ##save_2d_view(treated_frame, f"label{p}_split_result_watershed", label_dir, labels=True, axes=True)
 
        core = treated_frame[5:-5, 5:-5, 5:-5]
        zc, yc, xc = core.shape
        m = core > 0
        target = target_img[z0:z0+zc, y0:y0+yc, x0:x0+xc]
        target[m] = core[m]
 
        recovered_labels.append(p)
        recovered_volumes.append(vol)
 
    return recovered_labels, recovered_volumes, still_skipped_labels, still_skipped_volumes, new_label