from skimage import transform

def rescale(data, voxel_size_xy, voxel_size_z):
    
    """
    Rescale the given image to return an isotropic one.
    
    Parameters
    ----------
    data : numpy.array
        Non isotropic 3D image (containing 1 channels)
    voxel_size_xy : Float
        Pixel width.
    voxel_size_z : Float
        Voxel depth.

    Returns
    -------
    rescaled : numpy.array
        Rescaled, isotropic image.

    """    
    (z_size, channels, y_size, x_size) = data.shape  
    shape = (int(round(z_size * voxel_size_z)), channels, int(round(y_size * voxel_size_xy)), int(round(x_size * voxel_size_xy)))
    rescaled = transform.resize(data,shape)
    
    return rescaled