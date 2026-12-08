import numpy as np
import math
from math import pi
from scipy import ndimage
from scipy.spatial.distance import cdist
from skimage import measure, segmentation, morphology
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import pandas as pd
import time
import tifffile as tiff
import nd2
from pathlib import Path
import argparse
import sys
from _6_analysis.plot_distribution import plot_distribution
from _6_analysis.is_line_in_mask import is_line_in_mask

def nuclei_analysis(segmented_nuclei, binary_drm, binary_membranes, grayscale_nuclei, angle, z0, x0, output_dir):
    output_path = Path(output_dir)

    t1 = time.time()

    ########## Volume ##########
    print("Analysing: volumes...")
    volumes = np.unique(segmented_nuclei, return_counts=True)[1][1:] # label 0 is excluded

    plot_distribution(volumes, "Volume", output_path)

    print("Volumes analysed.")

    ########## Number of nuclei ##########
    nb_nuclei = int(len(volumes))
    print(f"Number of nuclei: {nb_nuclei}")

    ########## Membrane bottom surface ##########
    print("Extracting membrane bottom surface...")
    convex_hull_membranes = morphology.convex_hull_image(binary_membranes)

    #struct = morphology.ball(radius=10) 
    #closed_membranes = morphology.closing(binary_membranes, footprint=struct).astype(np.float32)

    verts_convex, faces_convex, normals_convex, _ = measure.marching_cubes(convex_hull_membranes)   # taking the surface of the membrane volume
    #verts, faces, _, _ = measure.marching_cubes(closed_membranes)                                   # taking the surface for plotting the membrane
    verts, faces, _, _ = measure.marching_cubes(binary_membranes)

    #save_2d_view(closed_membranes, "closed_membranes", output_path, axes=True)
    
    tolerance = 0.1  
    # extracting z component on normals_convex
    n_z = normals_convex[:,0]
    # mask of points to keep
    valid_verts_mask = n_z > tolerance
    # final faces with points kept
    faces_mask = np.all(valid_verts_mask[faces_convex], axis=1)
    bottom_faces = faces_convex[faces_mask]

    # Same reasoning for scaffold mask calculation
    surface_mask = segmentation.find_boundaries(convex_hull_membranes, mode='outer')
    dist_map = ndimage.distance_transform_edt(convex_hull_membranes)
    grad_z, _, _ = np.gradient(dist_map)
    scaffold_mask = surface_mask & (grad_z > tolerance)

    # Plotting the figures of membranes
    fig = plt.figure(figsize=(12, 6))

    ax1 = fig.add_subplot(121, projection='3d')
    mesh_vol = Poly3DCollection(verts[faces][:, :, [2, 1, 0]], alpha=0.5)
    mesh_vol.set_facecolor('salmon')
    ax1.add_collection3d(mesh_vol)
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.set_xlim(0, binary_membranes.shape[2])
    ax1.set_ylim(0, binary_membranes.shape[1])
    ax1.set_zlim(0, binary_membranes.shape[0])
    ax1.set_title("Membranes (Volume)")

    ax2 = fig.add_subplot(122, projection='3d')
    mesh = Poly3DCollection(verts_convex[bottom_faces][:, :, [2, 1, 0]], alpha=0.5)  # creation of the 3D surface
    mesh.set_facecolor('teal')
    mesh.set_alpha(0.5)
    ax2.add_collection3d(mesh)
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.set_zlabel('Z')
    ax2.set_xlim(0, binary_membranes.shape[2])
    ax2.set_ylim(0, binary_membranes.shape[1])
    ax2.set_zlim(0, binary_membranes.shape[0])
    ax2.set_title("Calculated Scaffold (Bottom Surface of Membranes)")

    plt.tight_layout()
    plt.savefig(output_path / "scaffold_membranes.png", dpi=500, bbox_inches='tight')
    plt.close()

    # Z0 and X0 from membrane surface — NOT WORKING, commented out
    # The block below attempts to re-derive the scaffold origin (Z0, X0) from
    # the convex hull of the membranes. It does not produce reliable results
    # for the current image set and has therefore been disabled. z0 and x0
    # from the preprocessing step (passed as arguments) are used instead.
    Z0, X0 = "", ""

    # # Calculating Z0 and X0
    # Z, Y, X = scaffold_mask.shape
    # y_inds = np.arange(start=0, stop=Y, step=20)
    # y_inds[-1] = Y
    # z_mins = []
    # x_centers = []
    # xa = X//2 - 50
    # xb = X//2 + 50
    # za = 0
    # zb = Z//2
    # for i in range(len(y_inds) - 1):
    #     ya = y_inds[i]
    #     yb = y_inds[i+1]
    #
    #     slice_img = scaffold_mask[za:zb, ya:yb, xa:xb]
    #     zs, ys, xs = np.where(slice_img)
    #     if zs.size > 0:
    #         ind_z = np.argmin(zs)
    #         z_mins.append(zs[ind_z]+za)
    #         x_centers.append(xs[ind_z]+xa)
    # z_mins = np.array(z_mins)
    # x_centers = np.array(x_centers)
    # if len(z_mins) > 0:
    #     Z0 = np.mean(z_mins)
    #     X0 = np.mean(x_centers)
    # else:
    #     Z0, X0 = "", ""
    #
    # print(f"Z0 = {Z0} and Z = {Z}")
    # print(f"X0 = {X0} and X = {X}")

    print("Membrane bottom surface extracted.")

    ########## Characteristics from regionprops ##########
    print("Analysing: regional characteristics...")
    props = measure.regionprops(segmented_nuclei)

    elongations = []
    M_axis = []
    m_axis = []

    equivalent_diameters = []

    all_labels = []
    centroids = []

    sphericities = []

    for region in props:

        label = region.label

        if label != 0:
            all_labels.append(label)

            major_axis = region.axis_major_length
            minor_axis = region.axis_minor_length
            elongation = major_axis / minor_axis

            elongations.append(elongation)
            M_axis.append(major_axis)
            m_axis.append(minor_axis)

            centroids.append(region.centroid)

            equivalent_diameter = region.equivalent_diameter_area
            equivalent_diameters.append(equivalent_diameter)

            (z_min, y_min, x_min, z_max, y_max, x_max) = region.bbox
            nuclei = segmented_nuclei == label
            nucleus = nuclei[z_min:z_max+1, y_min:y_max+1, x_min:x_max+1]
            mesh_nuclei = measure.marching_cubes(nucleus)
            nuclei_surface = measure.mesh_surface_area(mesh_nuclei[0], mesh_nuclei[1])
            sphericity = (pi * (equivalent_diameter**2)) / nuclei_surface

            sphericities.append(sphericity)


    ##### Major and minor axes #####

    # Plotting major and minor axes visualization
    M_axis = np.array(M_axis)
    m_axis = np.array(m_axis)

    plt.figure()
    plt.scatter(M_axis, m_axis)

    slope, intercept = np.polyfit(M_axis, m_axis, 1)
    correlation_matrix = np.corrcoef(M_axis, m_axis)
    r_squared = correlation_matrix[0, 1]**2
    regression_line = slope * M_axis + intercept
    plt.plot(M_axis, regression_line, color='red', linewidth=2, label="Regression Line")
    equation_text = f"$y = {slope:.4f}x + {intercept:.4f}$\n$R^2 = {r_squared:.3f}$"
    plt.gca().text(0.05, 0.95, equation_text, transform=plt.gca().transAxes,
               fontsize=12, verticalalignment='top', 
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    plt.title("Length of Major and Minor Axes")
    plt.xlabel("Major axis")
    plt.ylabel("Minor axis")
    plt.savefig(output_path / "major_minor_axes.png", dpi=500, bbox_inches='tight')
    plt.close()

    ##### Elongation #####

    # Plotting elongation distribution
    elongations = np.array(elongations)
    plot_distribution(elongations, "Elongation", output_path)

    ##### Sphericity #####

    # Plotting sphericity distribution
    sphericities = np.array(sphericities)
    plot_distribution(sphericities, "Sphericity", output_path)

    ##### Equivalent diameter #####

    # Plotting equivalent diameter distribution
    equivalent_diameters = np.array(equivalent_diameters)
    plot_distribution(equivalent_diameters, "Equivalent Diameter", output_path, axis="Equivalent Diameter (µm)")

    print("Regional characteristics analysed.")

    ########## Distance to the scaffold ##########
    print("Analysing: Distance to the scaffold...")

    # Calculating for each centroid its (euclidean) distance to the scaffold
    dist_map_scaffold = ndimage.distance_transform_edt(~scaffold_mask)
    dist_to_scaffold = []
    for z, y, x in centroids:
        dist_to_scaffold.append(dist_map_scaffold[int(z), int(y), int(x)])
    dist_to_scaffold = np.array(dist_to_scaffold)
    
    # Plotting the distribution
    plot_distribution(dist_to_scaffold, "Distance to the Scaffold", output_path, axis="Distance to the Scaffold (µm)")

    # Plotting the elongation in regard to the distance to the scaffold
    plt.figure()
    plt.scatter(dist_to_scaffold, elongations)

    slope, intercept = np.polyfit(dist_to_scaffold, elongations, 1)
    correlation_matrix = np.corrcoef(dist_to_scaffold, elongations)
    r_squared = correlation_matrix[0, 1]**2
    regression_line = slope * dist_to_scaffold + intercept
    plt.plot(dist_to_scaffold, regression_line, color='red', linewidth=2, label="Regression Line")
    equation_text = f"$y = {slope:.4f}x + {intercept:.4f}$\n$R^2 = {r_squared:.3f}$"
    plt.gca().text(0.05, 0.95, equation_text, transform=plt.gca().transAxes,
               fontsize=12, verticalalignment='top', 
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

    plt.title("Nucleus Elongation vs. Distance to the Scaffold")
    plt.xlabel("Distance to the Scaffold (µm)")
    plt.ylabel("Elongation")
    plt.savefig(output_path / "elongation_vs_distance_to_scaffold.png", dpi=500, bbox_inches='tight')
    plt.close()

    print("Distance to the scaffold analysed.")

    ########## Density ##########
    print("Analysing: Density...")

    # Calculating the density along the oriented surface of grooves (along Z axis oriented on X, and taking into account full Y length)

    props = measure.regionprops(binary_membranes)
    (z_min, y_min, x_min, z_max, y_max, x_max) = props[0].bbox

    centroids = np.array(centroids)

    real_centroids = np.zeros_like(centroids)
    real_centroids[:,0] = centroids[:,0] - z0                                    # adjusting Z0
    real_centroids[:,1] = centroids[:,1]
    real_centroids[:,2] = centroids[:,2] - x0                                    # adjusting X0

    densities, interval = [], 10                                              # intervals of 10 µm along Z axis
    max_height = int(interval* (np.max(real_centroids[:, 0])//interval + 1))    # maximal height (last value in intervals)
    
    if angle == pi : # in this case, the walls are considered to be parallel to Z axis
        area_per_step = interval * (y_max - y_min) * 2   # 2 rectangles because 2 walls, area of one interval
    else : # for other angles, the surface is oriented between Z and X axes
        area_per_step = (interval / math.cos(angle/2)) * (y_max - y_min) * 2     # 2 rectangles because 2 walls, area of one interval
        
    bins = np.arange(np.min(real_centroids[:,0]), max_height, interval)
    counts, bin_edges = np.histogram(real_centroids[:, 0], bins=bins)

    for i in range(len(counts)):
        n_nuclei = counts[i]
        if angle == pi and i == len(counts)-1:
            current_area = area_per_step + (250 * (y_max - y_min))
        else:
            current_area = area_per_step
        densities.append(n_nuclei / (current_area * 1e-8))

    # Plotting the density
    fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2, sharey=True, figsize=(15, 5))
    bin_centers = bin_edges[:-1] + (interval / 2)

    ax2.barh(bin_centers, densities, height=interval*0.8, color='skyblue', edgecolor='black')
    ax1.scatter(real_centroids[:,2], real_centroids[:,0], s=volumes/100, alpha=0.4)

    #ax1.axis('equal')
    ax1.grid(visible=True, linestyle='--')
    ax2.grid(visible=True, axis='x', linestyle='--')
    #ax1.set_ylim(10*math.ceil(np.max(real_centroids[:,0])/10)+10)
    x_left = 0 - x0 - 20
    x_right = binary_membranes.shape[2] - x0 + 20
    ax1.set_xlim(x_left, x_right)
    ax1.set_ylim(np.min(real_centroids[:,0]), max_height)
    
    ax1.set_title("Nuclei Centroids")
    ax2.set_title("Nuclei Density along the Vertical Axis")
    ax1.set_ylabel('Z (µm)')
    ax1.set_xlabel('X (µm)')
    ax2.set_xlabel('Nuclei Density (Number of Nuclei / cm$^2$)')
    fig.savefig(output_path / f"density.png")
    plt.close(fig)

    print("Density analysed.")

    ########## Distance between points ##########
    print("Analysing: distance between points...")

    # Computing a mask from membranes
    scaffold_mask = np.zeros_like(binary_drm, dtype=bool)
    for x in range(binary_membranes.shape[2]):
        slice_x = binary_membranes[:, :, x]
        if np.any(slice_x):
            scaffold_mask[:, :, x] = morphology.convex_hull_image(slice_x)
    scaffold_mask = ndimage.binary_fill_holes(scaffold_mask)
    struct = morphology.ball(5)
    scaffold_mask = morphology.closing(scaffold_mask, struct)

    ##save_2d_view(scaffold_mask.astype(np.float32), "membrane_mask", output_path, axes=True)

    # Calculating the distance to the nearest nuclei, for each nucleus
    nuclei_distances = cdist(centroids, centroids)
    all_labels = np.array(all_labels)

    num_neighbours = 6
    distance_max = 50

    closest_distances = np.full((nb_nuclei, num_neighbours), np.inf)    # i-the contains the distance to the j-th closest nuclei in distance max
    closest_labels = np.zeros((nb_nuclei, num_neighbours))                # labels of closest nuclei, in regards to 'closts_nuclei' variable

    for i in range(nb_nuclei):
        row_distances = nuclei_distances[i, :]
        sorted_idx = np.argsort(row_distances)
        
        count = 0

        for nb_idx in sorted_idx[1:]:
            if count >= num_neighbours: break   # Enough neighbours found

            d = row_distances[nb_idx]
            if d > distance_max: break          # Too far
            
            if is_line_in_mask(centroids[i], centroids[nb_idx], scaffold_mask):
                closest_distances[i, count] = d
                closest_labels[i, count] = all_labels[nb_idx]
                count += 1
        
    # Counting number of neighbours
    neighbour_counts = np.sum(closest_distances != np.inf, axis=1)

    # Plotting centroids in 3D with volume and number of neighbours
    fig = plt.figure(figsize=(10,10))
    ax = fig.add_subplot(projection='3d')
    sc = ax.scatter(real_centroids[:,2], real_centroids[:,1], real_centroids[:,0], s=volumes/20, 
                    c=neighbour_counts, cmap='jet', alpha=0.8, vmin=0, vmax=num_neighbours) # X, Y, Z
    cbar = fig.colorbar(sc, ax=ax, shrink=0.5, aspect=10)
    cbar.set_label(f"Number of Neighbors (within {distance_max} µm)")
    cbar.set_ticks(np.arange(0, num_neighbours + 1))
    ax.set_title("Centroid Positions")
    ax.set_xlabel("X (Groove's width, µm)")
    ax.set_ylabel("Y (Groove's length, µm)")
    ax.set_zlabel("Z (Groove's height, µm)")
    fig.savefig(output_path / f"centroids.png")
    plt.close(fig)

    # Plotting the distance to the scaffold vs the number of neighbours
    plt.figure()
    plt.scatter(dist_to_scaffold, neighbour_counts)
    plt.title("Number of Neighbors vs. Distance to the Scaffold")
    plt.xlabel("Distance to the Scaffold (µm)")
    plt.ylabel(f"Number of Neighbors (within {distance_max} µm)")
    plt.savefig(output_path / "num_neighbors_vs_dist_to_scaffold.png", dpi=500, bbox_inches='tight')
    plt.close()

    # Plotting the Z value vs the number of neighbours
    plt.figure()
    plt.scatter(real_centroids[:,0], neighbour_counts)
    plt.title("Number of Neighbors vs. Distance along the Z Axis")
    plt.xlabel("Distance along the Z Axis (µm)")
    plt.ylabel(f"Number of Neighbors (within {distance_max} µm)")
    plt.savefig(output_path / "num_neighbors_vs_dist_z.png", dpi=500, bbox_inches='tight')
    plt.close()

    # Plotting the distance distribution to the closest neighbour
    nearest_distances = closest_distances[:, 0]
    mask_has_neighbor = (nearest_distances != np.inf)

    valid_dist_to_scaffold = np.array(dist_to_scaffold)[mask_has_neighbor]
    valid_distances = nearest_distances[mask_has_neighbor]

    if len(valid_distances) > 0:
        plot_distribution(valid_distances, "Distance to Closest Neighbor", output_path, axis="Distance to Closest Neighbor (µm)")
    else:
        print("No valid distance found.")

    # Plotting the distance to the closest neighbor vs the distance to the scaffold
    if len(valid_distances) > 0:
        plt.figure()
        plt.scatter(valid_dist_to_scaffold, valid_distances)

        slope, intercept = np.polyfit(valid_dist_to_scaffold, valid_distances, 1)
        correlation_matrix = np.corrcoef(valid_dist_to_scaffold, valid_distances)
        r_squared = correlation_matrix[0, 1]**2
        regression_line = slope * valid_dist_to_scaffold + intercept
        plt.plot(valid_dist_to_scaffold, regression_line, color='red', linewidth=2, label="Regression Line")
        equation_text = f"$y = {slope:.4f}x + {intercept:.4f}$\n$R^2 = {r_squared:.3f}$"
        plt.gca().text(0.05, 0.95, equation_text, transform=plt.gca().transAxes,
                fontsize=12, verticalalignment='top', 
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))

        plt.title("Distance to the Closest Neighbor vs. Distance to the Scaffold")
        plt.xlabel("Distance to the Scaffold")
        plt.ylabel(f"Distance to the Closest Neighbor (µm)")
        plt.savefig(output_path / "dist_neighbor_vs_dist_to_scaffold.png", dpi=500, bbox_inches='tight')
        plt.close()

    print("Distance between points analysed.")

    t2 = time.time()
    t = t2 - t1

    ########## Export to CSV ##########
    print("Exporting data to CSV...")
    
    data = {
        "Label": all_labels,
        "Raw_Centroids_X": centroids[:,2],
        "Raw_Centroids_Y": centroids[:,1],
        "Raw_Centroids_Z": centroids[:,0],
        "Volume": volumes,
        "Elongation": elongations,
        "Major_axis": M_axis,
        "Minor_axis": m_axis,
        "Sphericity": sphericities,
        "Equivalent_Diameter": equivalent_diameters,
        "Distance_to_Scaffold": dist_to_scaffold,
        "Neighbor_Count": neighbour_counts,
        "Nearest_Neighbor_Distance": nearest_distances,
        "Time": t
    }

    df = pd.DataFrame(data)

    csv_filename = output_path / "nuclei_analysis_results.csv"
    df.to_csv(csv_filename, index=False, sep=',', encoding='utf-8')

    print(f"Data successfully exported to {csv_filename}")

    ########## Export X and Z values ##########
    print("Exporting origin coordinates...")
    
    origin_file = output_path / "origin_coordinates.txt"
    with open(origin_file, "w", encoding="utf-8") as f:

        f.write("--- z0 and x0 from preprocessing ---\n")
        f.write(f"z0 (intersection): {z0} µm\n")
        f.write(f"x0 (intersection): {x0} µm\n\n")
        
        f.write("--- Z0 and X0 from membrane surface ---\n")
        f.write(f"Z0: {Z0} µm\n")
        f.write(f"X0: {X0} µm\n")
        
    print(f"Origin coordinates saved in: {origin_file}")


