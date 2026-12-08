import numpy as np
from scipy import ndimage
import math

def rotation_phi(image, phi) :
    
    (Z,Y,X) = np.shape(image)
    
    rotated = ndimage.rotate(image[:,:,0], math.degrees(phi), reshape=True)
    
    (new_Z, new_Y) = np.shape(rotated)
    
    transformed_image = np.zeros((new_Z, new_Y, X), dtype=int)
    
    transformed_image[:,:,0] = rotated
    
    for k in range(1,X) :
        transformed_image[:,:,k] = ndimage.rotate(image[:,:,k], math.degrees(phi), reshape=True)
    
    return transformed_image