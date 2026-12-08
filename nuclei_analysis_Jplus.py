#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
nuclei_analysis_Jplus.py — Nucleus segmentation and analysis pipeline for the Jplus images.

This script processes raw confocal microscopy images (.nd2 format) from the Jplus
(J7, J10, J14, J18). For each input image, it creates a dedicated <image> folder
containing:

  - The final segmented nucleus image (final_output.tif)
  - A JSON summary of the segmentation passes (segmentation_summary.json)
  - Per-nucleus analysis results (centroid, volume, sphericity, nearest-neighbour distances,
    density along Z, contacts), saved in the "14 nuclei_analysis_results" subfolder(based on Dubois' work of analysis)
  - In debug mode only (-g / --debug): all intermediate 2-D views and 3-D .tif snapshots
    produced at every pipeline stage (preprocessing, axis definition, scaffold detection,
    enhancement, morphology, each segmentation pass), useful for troubleshooting a specific
    image without cluttering normal runs

Usage
-----
  python nuclei_analysis_Jplus.py -f <image.nd2> [options]
  python nuclei_analysis_Jplus.py -d <image_dir> [options]

Run with -h for the full list of options.

Pipeline summary
-----------------
1. Preprocessing    : isotropic rescaling, cropping, Z-axis flip correction, Gaussian denoising
2. Axis definition  : groove angle automatically detected from the filename
                      (find_groove_angle_using_fileName), membrane binarisation, double
                      rotation (phi around Z-Y plane, theta around Y-X plane) to align the image
                      with the groove coordinate system
3. Scaffold detection: convex-hull scaffold mask, RANSAC-fitted groove boundary (for angles != 180°)
4. Enhancement       : local cube-based nucleus contrast enhancement (tunable strength via
                      -a / --alpha, default 0.1)
5. Segmentation      : Otsu binarisation, multi-pass watershed segmentation with automatic
                      re-segmentation of oversized components, border-component removal
6. Analysis          : regional properties, density, distances, contact counting

Based on: nuclei_analysis_J0.py (original author: Pierre Maindron, modified by Anais Dubois)
Adapted for the Jplus images by: Jingxu Wei
Modified: September 2026
"""

import nd2
import napari
import numpy as np
import matplotlib.pyplot as plt
import os
import cv2
from pathlib import Path
import gc
from nd2 import nd2file
from skimage import transform, morphology, measure, filters, segmentation, exposure, util,graph,feature
from scipy import ndimage
import math
from math import pi
from sklearn.linear_model import LinearRegression, RANSACRegressor
from sklearn.cluster import KMeans
import tifffile
import os, sys, getopt, subprocess

from utiles import save_2d_view,binary
from _0_pre_treatement import rescale,crop
from _1_find_axes import membranes_binarisation,find_intersect_points,find_rotation_angle,rotation_phi,find_axis_origins
from _3_enhancement import cube_split_nucleus,find_reference_cube,merge_cubes,contrast
from _5_watershed import sum_DT,remove_border_components,crop_nucleus,local_grayscale_watershed,local_watershed,connexe_component_division,reassigne_label, resegment_pass
from _6_analysis.nuclei_analysis import nuclei_analysis
from utiles import save_2d_view, binary, find_groove_angle_using_fileName



def save_2d_view_debug(debug, *args, **kwargs):
    if debug:
        save_2d_view(*args, **kwargs)

def imwrite_debug(debug, *args, **kwargs):
    if debug:
        tifffile.imwrite(*args, **kwargs)


def main(fileName, dirName, output_dirName, debug=False, alpha=0.1):

    filepath_list = []

    if fileName != "NA":
        if os.path.isabs(fileName):
            filepath = fileName
        else:
            filepath = os.path.join(os.getcwd(), fileName)
        filepath_list.append(filepath)

    if dirName != "NA" :
        try :
            files = subprocess.run(["dir", "/b", os.path.join(dirName, "*.nd2")], capture_output=True, shell=True, text=True)
        except FileNotFoundError :
            print("This directory (" + dirName +") does not exist")
            sys.exit(1)

        directory_path = os.getcwd()

        files_names = files.stdout.split("\n")

        for name in files_names[:-1] :

            index = name.rfind('œ')
            if index != -1:
                nliste = list(name)
                nliste[index] = '£'
                name = ''.join(nliste)

            filepath = os.path.join(dirName, name) if os.path.isabs(dirName) else os.path.join(directory_path, dirName, name)
            filepath_list.append(filepath)

    for k, filepath in enumerate(filepath_list):

        #--------------------------------Read nd2 files--------------------------------
        # load, extract the nucleia and membrane, and blur
        img_name = os.path.basename(filepath)
        if output_dirName == "NA":
            result_dir = os.path.join(os.path.dirname(filepath), img_name + "_details")
        else:
            result_dir = os.path.join(output_dirName, img_name + "_details")
        os.makedirs(result_dir, exist_ok=True)
        if debug :
            os.makedirs(os.path.join(result_dir, "15 detail_3D"), exist_ok=True)


        image = nd2.imread(filepath)
        image = image[::-1,:,:,:]  # Flip the image along the z-axis to correct orientation
        image_nuclei = image[:,0,:,:]
        image_membrane = image[:,1,:,:]
        save_2d_view_debug(debug, image_nuclei, img_name + "_nuclei", result_dir + "/0 original image", labels=False, boxes=None, points=None, axes=True)
        save_2d_view_debug(debug, image_membrane, img_name + "_membrane", result_dir + "/0 original image", labels=False, boxes=None, points=None, axes=True)

        import tifffile

        imwrite_debug(debug, result_dir + '/15 detail_3D/image_nuclei.tif', image_nuclei.astype(np.float32))
        imwrite_debug(debug, result_dir + '/15 detail_3D/image_membrane.tif', image_membrane.astype(np.float32))

        # find the voxel size for rescaling
        with nd2.ND2File(filepath) as ndfile:
            voxel_size = ndfile.voxel_size()
            ndfile.close()
            voxel_size_xy = voxel_size[0]
            voxel_size_z = voxel_size[2]

        print (f"Voxel size in XY: {voxel_size_xy} um, Voxel size in Z: {voxel_size_z} um")

        # rescale the image and crop the excess voxels
        rescaled_image = rescale(image, voxel_size_xy, voxel_size_z)

        rescaled_nuclei, rescaled_membrane = crop(rescaled_image)
        imwrite_debug(debug, result_dir + '/15 detail_3D/rescaled_nulcei.tif', rescaled_nuclei.astype(np.float32))
        rescaled_nuclei = filters.gaussian(rescaled_nuclei, sigma=1)
        rescaled_membrane = filters.gaussian(rescaled_membrane, sigma=1)
        save_2d_view_debug(debug, rescaled_nuclei,"rescaled_cropped_blurred_nuclei", result_dir + "/1 rescaled", labels=False, boxes=None, points=None, axes=True)
        save_2d_view_debug(debug, rescaled_membrane,"rescaled_cropped_blurred_membrane", result_dir + "/1 rescaled", labels=False, boxes=None, points=None, axes=True)

        binary_membranes = membranes_binarisation(rescaled_membrane)
        save_2d_view_debug(debug, binary_membranes, "binary_membranes", result_dir + "/2 binary_membranes",labels=False, boxes=None, points=None, axes=True)
        imwrite_debug(debug, result_dir + '/15 detail_3D/rescaled_nulcei_blurred.tif', rescaled_nuclei.astype(np.float32))
        imwrite_debug(debug, result_dir + '/15 detail_3D/rescaled_membrane_blurred.tif', rescaled_membrane.astype(np.float32))

        # find the angle, find the coordiante origin of the axis
        angle = find_groove_angle_using_fileName(filepath)
        ## Find the position of the groove in the images set of coordinates
        ## (rotation and translation) to define a new set of axis

        # find phi
        intersection_points = find_intersect_points(binary_membranes, angle)
        phi = find_rotation_angle(intersection_points[:,1], intersection_points[:,0])

        # Apply a rotation of angle phi on the og membranes image + binarization
        rotated_membranes = ndimage.rotate(rescaled_membrane, math.degrees(phi), axes=(0,1))

        binary_rotated_membranes = membranes_binarisation(rotated_membranes)

        # Find Theta
        intersection_points = find_intersect_points(binary_rotated_membranes, angle)

        theta = find_rotation_angle(intersection_points[:,1], intersection_points[:,2])

        # Apply a rotation of angle theta on the og image + binarization
        double_rotated_membranes = ndimage.rotate(rotated_membranes, -math.degrees(theta), axes=(1,2))
        double_rotated_nuclei = ndimage.rotate(rescaled_nuclei, -math.degrees(theta), axes=(1,2))
        save_2d_view_debug(debug, double_rotated_membranes, "double_rotated_membranes", result_dir + "/3 double_rotated", labels=False, boxes=None, points=None, axes=True)
        save_2d_view_debug(debug, double_rotated_nuclei, "double_rotated_nuclei", result_dir + "/3 double_rotated", labels=False, boxes=None, points=None, axes=True)

        binary_drm = membranes_binarisation(double_rotated_membranes)

        # Getting x0 and z0
        intersection_points = find_intersect_points(binary_drm, angle)

        z0, x0 = find_axis_origins(intersection_points)

        print(z0, x0)
        points = np.array([[z0, 0, x0]])
        save_2d_view_debug(debug, double_rotated_nuclei, "image_nuclei_z0x0", result_dir + "/4 image_nuclei_z0x0", labels=False, boxes=None, points=points, axes=True)

        #--------------------------------FIND THE SCAFFOLD---------------------------------

        # membrane enhancement
        #cropped_membrane = exposure.equalize_hist(cropped_membrane)
        #xy3,xz3,yz3 = save_orthogonal_views(cropped_membrane,projection="max", name = 'cropped_membrane_equalized_global', cmap="turbo")

        # find scaffold mask
        scaffold_mask = np.zeros_like(binary_membranes, dtype=bool)
        for x in range(binary_membranes.shape[2]):
            slice_x = binary_membranes[:,:,x]
            if np.any(slice_x):
                scaffold_mask[:,:,x] = morphology.convex_hull_image(slice_x)
        scaffold_mask = ndimage.binary_fill_holes(scaffold_mask)
        struct = morphology.ball(5)
        scaffold_mask = morphology.closing(scaffold_mask, struct)

        save_2d_view_debug(debug, scaffold_mask, "scaffold_mask", result_dir + "/ scaffold_mask", labels=False, boxes=None, points=None, axes=True)

        scaffold = segmentation.find_boundaries(scaffold_mask, mode='outer')
        scaffold_valid = np.any(scaffold,axis=1, keepdims=True)
        scaffold_valid = np.repeat(scaffold_valid, scaffold.shape[1], axis=1)

        save_2d_view_debug(debug, scaffold_valid, "scaffold_valid", result_dir + "/ scaffold_valid", labels=False, boxes=None, points=None, axes=True)

        scaffold_real = np.zeros_like(scaffold_valid, dtype=bool)

        save_2d_view_debug(debug, scaffold_real, "scaffold_real", result_dir + "/ scaffold_real", labels=False, boxes=None, points=None, axes=True)

        for z in range(scaffold_valid.shape[0]):
            slice_z = scaffold_valid[z,:,:]
            x_size = slice_z.shape[1]

            x_left = None # now didn't find any pixel from left
            for x in range (x_size):
                if np.any(slice_z[:,x]):
                    x_left = x
                    break

            for x in range (x_size-1,-1,-1):
                if np.any(slice_z[:,x]):
                    x_right = x
                    break

            if x_left is None or x_right is None:
                continue

            scaffold_real[z,:,:x_left+1] = slice_z[:,:x_left+1]
            scaffold_real[z,:,x_right:] = slice_z[:,x_right:]

        filled_scaffold = np.zeros_like(scaffold_real, dtype=bool)

        imwrite_debug(debug, result_dir + '/15 detail_3D/scaffold.tif', scaffold_real.astype(np.float32))

        for z in range(scaffold_real.shape[0]):
            slice_z = scaffold_real[z,:,:]
            filled_slice = morphology.convex_hull_image(slice_z)
            filled_scaffold[z,:,:] = filled_slice
        save_2d_view_debug(debug, filled_scaffold, "filled_scaffold", result_dir + "/5 filled_scaffold",labels=False, boxes=None, points=None, axes=True)

        # find the straight line boundary of the scaffold (RANSAC)
        base_slice = filled_scaffold[:,0,:]

        cropped_base_slice = base_slice[:int(base_slice.shape[0]*0.75),:]
        for i in range(cropped_base_slice.shape[1]):
            nx = np.nonzero(cropped_base_slice[:,i])[0]
            if len(nx) > 0:
                x_left = i
                break
        for j in range(cropped_base_slice.shape[1]-1,-1,-1):
            nx = np.nonzero(cropped_base_slice[:,j])[0]
            if len(nx) > 0:
                x_right = j
                break

        if angle == pi:
            mask_boundary_2d = np.ones(base_slice.shape, dtype=bool)
            mask_boundary_2d[:,0:x_left] = False
            mask_boundary_2d[:,x_right+1:] = False

            final_mask_3d = np.repeat(mask_boundary_2d[:,np.newaxis,:], filled_scaffold.shape[1], axis=1)
            save_2d_view_debug(debug, final_mask_3d, "final_mask_3d", result_dir + "/6 final_mask_3d", labels=False, boxes=None, points=None, axes=True)


        else:

            list_xL = []
            list_xR = []

            for i in range(x_left, x_left+50):
                nz = np.nonzero(base_slice[:,i])[0]
                if len(nz) > 0:
                    list_xL.append((i,nz[0]))

            for j in range(x_right-50, x_right):
                nz = np.nonzero(base_slice[:,j])[0]
                if len(nz) > 0:
                    list_xR.append((j,nz[0]))

            pts_L = np.array(list_xL)
            pts_R = np.array(list_xR)

            xL_shifted = (pts_L[:,0]-x0).reshape(-1,1)
            zL_shifted = (pts_L[:,1]-z0)
            xR_shifted = (pts_R[:,0]-x0).reshape(-1,1)
            zR_shifted = (pts_R[:,1]-z0)

            ransac_model_L = RANSACRegressor(estimator=LinearRegression(fit_intercept=False))
            ransac_model_L.fit(xL_shifted, zL_shifted)

            ransac_model_R = RANSACRegressor(estimator=LinearRegression(fit_intercept=False))
            ransac_model_R.fit(xR_shifted, zR_shifted)

            x_coords = np.arange(base_slice.shape[1])
            x_coords_shifted = (x_coords - x0).reshape(-1,1)

            z_pred_L = ransac_model_L.predict(x_coords_shifted) + z0
            z_pred_R = ransac_model_R.predict(x_coords_shifted) + z0
            z_boundary = np.where(x_coords < x0, z_pred_L, z_pred_R)

            z_mask = np.arange(base_slice.shape[0]).reshape(-1,1)
            mask_boundary_2d = z_mask > z_boundary.reshape(1,-1)

            mask_boundary_2d[:,0:x_left] = False
            mask_boundary_2d[:,x_right+1:] = False

            final_mask_3d = np.repeat(mask_boundary_2d[:,np.newaxis,:], filled_scaffold.shape[1], axis=1)
            save_2d_view_debug(debug, final_mask_3d, "final_mask_3d", result_dir + "/6 final_mask_3d", labels=False, boxes=None, points=None, axes=True)
            imwrite_debug(debug, result_dir + '/15 detail_3D/final_mask_3d.tif', final_mask_3d.astype(np.float32))

        #——————————————————————————————————visualize the scaffold boudaries——————————————————————————————————————————————
        # visualize the scaffold boudaries

        if debug:
            projection_membrane = np.max(double_rotated_membranes, axis=1)

            plt.figure(figsize=(9, 8))

            plt.imshow(projection_membrane, cmap='gray', origin = 'lower')
            plt.colorbar(shrink=0.75, fraction=0.04, pad=0.02, aspect=25)

            plt.imshow(mask_boundary_2d, cmap='gray', alpha=0.15, origin = 'lower')

            if angle != pi:
                plt.plot(x_coords, z_boundary, color='lime', linestyle='--', linewidth=2, label='RANSAC boundary')
                plt.scatter([x0], [z0], color='cyan', s=100, marker='x', linewidths=2.5, label='(x0, z0)', zorder=5)
                plt.legend(loc='upper left',bbox_to_anchor=(1.15, 1),fontsize=10,frameon=False)

            plt.xlabel('X', fontsize=12) 
            plt.ylabel('Z', fontsize=12)  
            plt.title('Membrane with boundary lines and mask', fontsize=14, pad=12) 
            plt.tight_layout()  

            plt.savefig(result_dir + "/membrane_with_boundary_lines_and_mask.png",dpi=300, bbox_inches="tight")
            #plt.show()

        if debug:
            projection_nuclei = np.max(double_rotated_nuclei, axis=1)

            plt.figure(figsize=(9, 8))

            plt.imshow(projection_nuclei, cmap='gray', origin = 'lower')
            plt.colorbar(shrink=0.75, fraction=0.04, pad=0.02, aspect=25)

            plt.imshow(mask_boundary_2d, cmap='gray', alpha=0.15, origin = 'lower')

            if angle != pi:
                plt.plot(x_coords, z_boundary, color='lime', linestyle='--', linewidth=2, label='RANSAC boundary')
                plt.scatter([x0], [z0], color='cyan', s=100, marker='x', linewidths=2.5, label='(x0, z0)', zorder=5)
                plt.legend(loc='upper left',bbox_to_anchor=(1.15, 1),fontsize=10,frameon=False)

            plt.xlabel('X', fontsize=12) 
            plt.ylabel('Z', fontsize=12)  
            plt.title('Nuclei with boundary lines and mask', fontsize=14, pad=12) 
            plt.tight_layout()

            plt.savefig(result_dir + "/nuclei_with_boundary_lines_and_mask.png",
            dpi=300, bbox_inches="tight")
            #plt.show()

        nucleus_real = np.where(final_mask_3d, rescaled_nuclei, 0)
        save_2d_view_debug(debug, nucleus_real, "nucleus_real", result_dir + "/7 nucleus_in_scaffold",labels=False, boxes=None, points=None, axes=True)
        imwrite_debug(debug, result_dir + '/15 detail_3D/nucleus_real.tif', nucleus_real.astype(np.float32))

        #————————————————————————————————————————————————ENHANCEMENT OF THE NUCLEUS——————————————————————————————————————————————

        cube_nucleus_list, coords = cube_split_nucleus(nucleus_real)

        reference_intensity, reference_place = find_reference_cube(cube_nucleus_list)

        original_shape = nucleus_real.shape

        total_enhanced_nucleus = contrast("multi", cube_nucleus_list, reference_place, coords, original_shape,alpha=alpha)

        imwrite_debug(debug, result_dir + '/15 detail_3D/total_enhanced_nucleus.tif', total_enhanced_nucleus.astype(np.float32))
        save_2d_view_debug(debug, total_enhanced_nucleus, "total_enhanced_nucleus", result_dir + "/8 enhanced_nucleus", labels=False, boxes=None, points=None, axes=True)

        # Morphology
        #gaussian filter
        blurred = filters.gaussian(total_enhanced_nucleus, sigma=1)
        #viewer = napari.Viewer()
        #viewer.add_image(blurred, name='blurred', colormap='turbo')
        #napari.run()
        save_2d_view_debug(debug, blurred, "blurred", result_dir + "/9 blurred_enhanced_nucleus",labels=False, boxes=None, points=None, axes=True)

        # opening: move noise: with gray-level image
        opening = morphology.opening(blurred, morphology.ball(1)) # move noise # if use 2 generate a lot big components, then try 1
        # closing: fill holes
        closing = morphology.closing(opening, morphology.ball(1)) # dilate + erode # if use 2 generate a lot big components, then try 1
        save_2d_view_debug(debug, closing, "opening+closing", result_dir + "/10 morhology_opening_closing",labels=False, boxes=None, points=None, axes=True)
        imwrite_debug(debug, result_dir + '/15 detail_3D/closing.tif', closing.astype(np.float32))

        #---------------------------------Nucleus BINARY-----------------------------------------------------------
        treated_binary_image = binary(closing, method='otsu')
        #viewer = napari.Viewer()
        #viewer.add_image(treated_binary_image, name='treated_binary_image', colormap='turbo')
        #napari.run()
        save_2d_view_debug(debug, treated_binary_image, "treated_binary_image", result_dir + "/11 treated_binary_image", labels=False, boxes=None, points=None, axes=True)
        imwrite_debug(debug, result_dir + '/15 detail_3D/treated_binary_image.tif', treated_binary_image.astype(np.float32))

        #---------------------------------LABEL THE COMPONENTS-----------------------------------------------------------
        (labelled_img, nb_components) = ndimage.label(treated_binary_image)

        labels, volumes = np.unique(labelled_img, return_counts=True) # unique:find all the non_repeated elements
        v_min1 = 500

        lut = np.zeros(labels.max() + 1, dtype=int)
        new_labels = 1
        for p in labels[1:]:  # skip the background label 0
            if volumes[p] >= v_min1:
                lut[p] = new_labels
                new_labels += 1

        resulting_img = lut[labelled_img]
        closing = morphology.closing(resulting_img, morphology.ball(1)) # dilate + erode

        #viewer = napari.Viewer()
        #viewer.add_labels(closing, name='final_labelled_img')

        #viewer.scale_bar.visible = True
        #viewer.scale_bar.unit = 'um'
        #viewer.axes.visible = True
        #viewer.dims.axis_labels = ['Z', 'Y', 'X']
        save_2d_view_debug(debug, closing, "final_labelled_img", result_dir + "/12 binary_labelled_img", labels=True, boxes=None, points=None, axes=True)
        imwrite_debug(debug, result_dir + '/12 binary_labelled_img/binary_output.tif', closing.astype(np.float32))

        #---------------------------------SEGMENTATION OF THE NUCLEUS---------------------------------
        import json
        from tqdm import tqdm

        labelled_img = closing
        labels, volumes = np.unique(labelled_img, return_counts=True)

        new_label = 1
        final_labelled_img = np.zeros_like(labelled_img)

        v_max = 30000
        skipped_labels = []
        skipped_volumes = []

        # ==== first try: segment using the enhanced grayscale image ======
        for p in tqdm(labels[1:], desc="Segmenting nuclei (pass 1)"):

            if volumes[p] > v_max:
                skipped_labels.append(p)
                skipped_volumes.append(volumes[p])
                continue

            frame, grayscale_frame, indexes = crop_nucleus(labelled_img, total_enhanced_nucleus, p)

            try:
                n = connexe_component_division(frame, grayscale_frame, volumes[p], v_min=500, new_label=1,
                                                previous_label=p, output_path=None, distance_type="sum", its=2, save=None)
                treated_frame, new_label = reassigne_label(frame, grayscale_frame, n, new_label, p,
                                                            output_path=None, distance_type="sum", deep=True, its=2, save=False)

                # write the treated frame back to the final labelled image
                z0, y0, x0 = indexes
                core = treated_frame[5:-5, 5:-5, 5:-5]
                zc, yc, xc = core.shape
                m = core > 0
                target = final_labelled_img[z0:z0+zc, y0:y0+yc, x0:x0+xc]
                target[m] = core[m]

            except Exception as e:
                print(f"Component {p} (volume={volumes[p]}) skipped due to error during segmentation: {e}")
                skipped_labels.append(p)
                skipped_volumes.append(volumes[p])

        imwrite_debug(debug, result_dir + '/15 detail_3D/pass1_labelled_img.tif', final_labelled_img.astype(np.float32))

        #==============re-segmentation passes 3, 4, 5... on anything still above v_max, all through the same loop ==============
        v_min = 500
        v_max = 3000
        max_passes = 10  

        all_recovered = []
        all_still_skipped = []

        pass_num = 2
        while pass_num <= max_passes:

            if pass_num == 2:
                source_img = labelled_img
                current_labels, current_volumes = skipped_labels, skipped_volumes
                output_dir = result_dir + "/13 final_segmentation/problematic_nuclei"
            else:
                source_img = final_labelled_img
                labels_now, volumes_now = np.unique(final_labelled_img, return_counts=True)
                mask_large = (labels_now != 0) & (volumes_now > v_max)
                current_labels, current_volumes = labels_now[mask_large], volumes_now[mask_large]
                output_dir = result_dir + f"/13 final_segmentation/problematic_nuclei_pass{pass_num}"

            if len(current_labels) == 0:
                print(f"No more components above {v_max}. Stopping after pass {pass_num - 1}.")
                break

            print(f"--- Pass {pass_num}: {len(current_labels)} component(s) to re-segment ---")

            recovered_labels, recovered_volumes, still_skipped_labels, still_skipped_volumes, new_label = resegment_pass(source_img=source_img, target_img=final_labelled_img, labels=current_labels, volumes=current_volumes, v_min=v_min, output_dir=output_dir, distance_type="sum", new_label=new_label, method='kmeans', nucleus_real=nucleus_real)
            print(f"Pass {pass_num}: recovered {len(recovered_labels)}/{len(current_labels)} components")
            print(f"Still skipped labels (pass {pass_num}): {still_skipped_labels}")

            all_recovered.append((pass_num, recovered_labels, recovered_volumes))
            all_still_skipped.append((pass_num, still_skipped_labels, still_skipped_volumes))

            save_2d_view_debug(debug, final_labelled_img, f"pass{pass_num}_segmentation", result_dir + "/13 final_segmentation",labels=True, boxes=None, points=None, axes=True)
            imwrite_debug(debug, result_dir + f'/15 detail_3D/pass{pass_num}_labelled_img.tif', final_labelled_img.astype(np.float32))

            if len(recovered_labels) == 0:
                print(f"No components recovered in pass {pass_num}. Stopping to avoid infinite loop.")
                break

            pass_num += 1

        if pass_num > max_passes:
            print(f"Reached max_passes={max_passes}. Some components may still exceed {v_max}.")


        # ============remove the border components==============
        final_labelled_img, frac_components_removed, frac_volume_removed = remove_border_components(final_labelled_img)
        print(f"Numbers of components removed: {frac_components_removed:.1%}, volumes:{frac_volume_removed:.1%}")

        # =========save the summary ===========
        summary = {
            "frac_components_removed_border": frac_components_removed,
            "frac_volume_removed_border": frac_volume_removed,
            "pass1_skipped": [
                {"label": int(l), "volume": int(v)} for l, v in zip(skipped_labels, skipped_volumes)
            ],
            "passes_recovered": [
                {
                    "pass": pn,
                    "recovered": [{"label": int(l), "volume": int(v)} for l, v in zip(rl, rv)],
                }
                for pn, rl, rv in all_recovered
            ],
            "passes_still_skipped": [
                {
                    "pass": pn,
                    "still_skipped": [{"label": int(l), "volume": int(v)} for l, v in zip(sl, sv)],
                }
                for pn, sl, sv in all_still_skipped
            ],
        }

        os.makedirs(result_dir + "/13 final_segmentation", exist_ok=True) 
        with open(result_dir + "/13 final_segmentation/segmentation_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f"Summary saved to {result_dir + '/13 final_segmentation/segmentation_summary.json'}")


        # final results
        #viewer = napari.Viewer()
        #viewer.add_labels(final_labelled_img, name='final_segmented_nuclei')
        #napari.run()
        save_2d_view(final_labelled_img, "final segmentation", result_dir + "/13 final_segmentation",
                     labels=True, boxes=None, points=None, axes=True)
        tifffile.imwrite(result_dir + '/final_output.tif', final_labelled_img.astype(np.float32))


        ###===================================================================
        ###===================Analysis(number/volume/sphericity)=============================
        ###===================================================================

        filter_type = "gaussian"
        segmented_file = result_dir + '/final_output.tif'
        output_dir = result_dir + '/14 nuclei_analysis_results'

        filepath_seg = Path(segmented_file)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Reading the segmented image
        with tifffile.TiffFile(filepath_seg) as file:
            segmented_nuclei = file.asarray()

        segmented_nuclei = segmented_nuclei.astype(np.int32)

        # Performing the analysis
        nuclei_analysis(segmented_nuclei, binary_drm, binary_drm, double_rotated_nuclei, angle, z0, x0, output_dir)

def print_help():
    print("\n")
    print("This script processes raw Jplus-batch confocal microscope images (.nd2), performing all the necessary operations to segment and analyse the nuclei, and saves the segmented images and the analysis results.")
    print("The script is executed via the following command line:")
    print("\t python nuclei_analysis_Jplus.py [-f fileName | -d directoryName] [-g] [-a alphaValue] [-o outputDirName] [-h]")
    print("\n")
    print("The parameters that can be used for the script execution are the following ones.")
    print("Mandatory parameters:")
    print("\t-f | --file <fileName> : name of the image to analyse (.nd2 image format is the only one accepted by the script).")
    print("\t\t OR")
    print("\t-d | --directory <directoryName> : if you want to analyze several images at once, name of the folder in which the images to be analyzed are stored (only .nd2 files present in the folder will be considered).")
    print("\n")
    print("Optionnal parameters:")
    print("\t-g | --debug : enables debug mode. Without this flag (normal mode), only the final segmentation result and the analysis results are saved. With this flag, all intermediate 2D views and 3D .tif snapshots produced at each pipeline stage are also saved.")
    print("\t-a | --alpha <alphaValue> : strength of the nucleus contrast enhancement (default: 0.1).")
    print("\t-o | --output-directory <outputDirName> : name of the folder in which the results produced by the script will be stored. If not given, a folder is automatically created next to each input image, named after that image.")
    print("\t-h | --help : displays this documentation.")
    print("\n")

if __name__ == "__main__":

    fileName = "NA"
    dirName = "NA"
    output_dirName = "NA"
    debug = False
    alpha = 0.1

    try:
        opts, args = getopt.getopt(sys.argv[1:], "hf:d:o:ga:", ["help", "file", "directory", "output-directory", "debug", "alpha="])
    except getopt.GetoptError:
        print("Unable to parse the arguments\n", file=sys.stderr)
        sys.exit(1)

    for opt, arg in opts:
        if opt == "-h" or opt == "--help":
            print_help()
            sys.exit(0)

        if opt == "-f" or opt == "file":
            fileName = arg
            if fileName[-4:] != ".nd2" :
                print("Wrong image file format, the input image must be an nd2 file (.nd2)")
                print(fileName)
                sys.exit(1)

        if opt == "-d" or opt == "directory":
            dirName = arg

        if opt == "-o" or opt == "output-directory":
            output_dirName = arg

        if opt == "-g" or opt == "--debug":
            debug = True

        if opt == "-a" or opt == "--alpha":
            alpha = float(arg)

    if fileName == "NA" and dirName == "NA":
        print("ERROR: the -f or -d options are mandatory")
        sys.exit(1)

    main(fileName, dirName, output_dirName, debug, alpha)