import numpy as np

def find_reference_cube(cube_nucleus_list):
    average_inten_groups = []

    for group in cube_nucleus_list:
        layer_mean = np.mean(group[group != 0])
        average_inten_groups.append(layer_mean)

    reference_intensity = np.argmax(average_inten_groups) #np.max return max number, np.argmax return the index of the max number
    reference_place = cube_nucleus_list[reference_intensity] # get the layer with the max average intensity
    print(reference_intensity)

    return reference_intensity, reference_place