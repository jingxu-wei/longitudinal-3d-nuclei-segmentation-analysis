from skimage import morphology, filters
import cv2
import numpy as np

def crop(data):
    
    """
    Crop the image along the X axis to reduce its size and save computation time

    Parameters
    ----------
    data : numpy.array
        3D image containing 2 channels.

    Returns
    -------
    cropped_nuclei : numpy.array
        Cropped 3D image, only the first channel of the input image.
    cropped_membranes : numpy.array
        Cropped 3D image, only the second channel of the input image.

    """
    
    kernel = morphology.disk(2)

    opened_membranes = cv2.morphologyEx(data[:,1,:,:], cv2.MORPH_OPEN, kernel)

    threshold = filters.threshold_otsu(opened_membranes)
    
    binary_img = opened_membranes > threshold
    
    (z_size, y_size,x_size) = np.shape(opened_membranes)

    left_lim, right_lim = 0, x_size

    for i in range(0,x_size//2,10) :
        if np.max(binary_img[:,:,i:i+10]) == 0 :
            left_lim = i
        
        if np.max(binary_img[:,:,x_size-i-10:x_size-i]) == 0 :
            right_lim = x_size-i
    
    return (data[:,0,:,left_lim:right_lim], data[:,1,:,left_lim:right_lim])