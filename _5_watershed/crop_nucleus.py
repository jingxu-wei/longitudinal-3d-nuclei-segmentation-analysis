import numpy as np

def crop_nucleus(labelled_nuclei, grayscale_nuclei, label):
    """
    Crop a 3-D image around the bounding box of the component with given label.

    A 5-voxel padding is added on all sides to provide context for the
    downstream watershed. The function returns both the cropped binary mask
    and the corresponding grayscale region.

    Parameters
    ----------
    labelled_nuclei : numpy.array (int)
        Full-size labelled connected-components image.
    grayscale_nuclei : numpy.array (float or int)
        Full-size grayscale image of the same volume.
    label : int
        Label value of the component to extract.

    Returns
    -------
    cropped_img : numpy.array (int)
        Binary mask of the component, padded to (Z+10, Y+10, X+10).
    cropped_gray_img : numpy.array (float)
        Grayscale sub-image with the same shape as cropped_img.
    origin : tuple of int
        (z_min, y_min, x_min) coordinates of the bounding-box corner in the
        original image (without padding). Used to place results back.
    """
        
    (z_size, y_size,x_size) = np.shape(labelled_nuclei)
    
    left_lim, right_lim = 0, x_size
    
    binary_img = labelled_nuclei == label
    
    (x, y, z) = np.nonzero(binary_img)
    
    down_lim, up_lim = np.min(x), np.max(x)
    
    front_lim, back_lim = np.min(y), np.max(y)
    
    left_lim, right_lim = np.min(z), np.max(z)
    
    Z, Y, X = up_lim - down_lim + 10, back_lim - front_lim + 10, right_lim - left_lim + 10
    
    cropped_img = np.zeros((Z, Y, X), dtype=int)
    cropped_gray_img = np.zeros((Z, Y, X))
    
    cropped_img[5:Z-5, 5:Y-5, 5:X-5] = binary_img[down_lim:up_lim,front_lim:back_lim,left_lim:right_lim]
    cropped_gray_img[5:Z-5, 5:Y-5, 5:X-5] = grayscale_nuclei[down_lim:up_lim,front_lim:back_lim,left_lim:right_lim]
    
    return (cropped_img, cropped_gray_img, (down_lim, front_lim, left_lim))
