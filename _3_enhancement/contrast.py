from skimage import filters
from .merge_cubes import merge_cubes
import numpy as np

def contrast(contrast_method, cube_split, reference_place, coords, original_shape,alpha=0.5):
    if contrast_method == "add":

        ref_threshold = filters.threshold_otsu(reference_place[reference_place != 0]) # only consider the non-zero pixels for thresholding

        treated_nucleus = []
        #layer_number = 1
        for group in cube_split:
            nonzero_voxels = group != 0  ######! inside_s_v
            layer_threshold = filters.threshold_otsu(group[nonzero_voxels]) # only consider the non-zero pixels for thresholding ####
            layer_binary = group > layer_threshold

            group_f = group.astype(np.float64) # group.dtype: uint16; threshold.dtype: int64

            offset = (ref_threshold - layer_threshold) * alpha
            group_f[layer_binary] += offset

            treated_nucleus.append(group_f)
            
            after_threshold = filters.threshold_otsu(group_f[group_f != 0]) 
            #print(f'threshold before: {layer_threshold:.1f}, target: {ref_threshold:.1f}, threshold after: {after_threshold:.1f}')
            #layer_number += 1
        total_enhanced_nucleus = merge_cubes(treated_nucleus, coords, original_shape)

    elif contrast_method == "multi":
        ref_threshold = filters.threshold_otsu(reference_place[reference_place != 0])

        treated_nucleus = []
        #layer_number = 1
        for group in cube_split:
            nonzero_voxels = group != 0
            layer_threshold = filters.threshold_otsu(group[nonzero_voxels])
            layer_binary = group > layer_threshold # just foreground

            group_f = group.astype(np.float64) # creat a new array for avoiding overflow, group.dtype: uint16; threshold.dtype: int64

            if layer_threshold == 0:
                treated_nucleus.append(group_f)
                continue

            full_gain = ref_threshold / layer_threshold
            #print(f'full_gain: {full_gain:.2f}')
            gain = 1.0 + (full_gain - 1.0) * alpha

            group_f[layer_binary] = group_f[layer_binary] * gain

            treated_nucleus.append(group_f)

            after_threshold = filters.threshold_otsu(group_f[group_f != 0])
            #print(f'threshold before: {layer_threshold:.1f}, target: {ref_threshold:.1f}, threshold after: {after_threshold:.1f}')
            #layer_number += 1
        total_enhanced_nucleus = merge_cubes(treated_nucleus, coords, original_shape)

    return total_enhanced_nucleus