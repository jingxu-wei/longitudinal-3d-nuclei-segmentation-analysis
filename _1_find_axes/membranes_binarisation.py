from skimage import morphology, filters
import cv2
import numpy as np

def membranes_binarisation(image):
    """
    Return a basic binary image form the grey-level input image 

    Parameters
    ----------
    image : numpy.array (float)
        Membranes channel of the 3D image to treat.

    Returns
    -------
    binary_membranes : numpy.array (binary)
        Treated image, binary image of the membrane channel.

    """
    kernel = morphology.ball(2)

    opened_membranes = morphology.opening(image, kernel)

    opened_membranes = filters.gaussian(opened_membranes, sigma=1)
    threshold = filters.threshold_otsu(opened_membranes)

    binary_img = opened_membranes > threshold

    binary_membranes = np.zeros(np.shape(image), dtype=int)
    binary_membranes[binary_img] = 1
    
    return binary_membranes