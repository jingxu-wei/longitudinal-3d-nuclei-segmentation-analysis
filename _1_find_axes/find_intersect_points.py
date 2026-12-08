import numpy as np
from math import pi

# defination of axes
def find_intersect_points(image, groove_angle):
    """
    Find the voxels - on each plan along the Y axis - matching the bottom/middle
    of the groove and return their coordinates

    Parameters
    ----------
    image : numpy.array (binary)
        Membranes binary images.
    groove_angle : float
        Size of the groove (pi, pi/2 or pi/4).

    Returns
    -------
    intersect_points : numpy.array
        Coordinates (z,y,x) of the voxels matching the groove's bottom/middle.

    """
    
    (Z, Y, X) = np.shape(image)
                
    intersect_points = []
    
    if groove_angle == pi/2 or groove_angle == pi/4 :
    
        for j in range(Y) :
            
            pixels = np.nonzero(image[:,j,:])
            
            if len(pixels[0]) > 0 :
                z_min = np.min(pixels[0])
                prop_out_pixels = -1
                
                if groove_angle == pi/2 :
                    z, z_max = z_min, z_min + 8
                else :
                    z, z_max = z_min - 10, z_min - 2
                
                # Find x0, the center of the groove (along x axis)
                while z < z_max :
                    liste = []
                    for i in range(X//2-20, X//2+20) :
                        xA, xD = i + X//2, i - X//2
                        
                        zAD = int(z + (X//2) / np.tan(groove_angle/2))
                        
                        a1 = (zAD - z) / (xA - i)
                        b1 = zAD - a1*xA
                    
                        a2 = (zAD - z) / (xD - i)
                        b2 = zAD - a2*xD
                                        
                        z_grid, x_grid = np.ogrid[:Z, :X]
                        
                        stack = np.where(np.logical_and(z_grid > a1*x_grid+b1, z_grid > a2*x_grid+b2), 0, image[z_grid,j,x_grid])
                        
                        all_pixels_l = np.unique(image[:,j,:i], return_counts=True)[1]
                        all_pixels_r = np.unique(image[:,j,i:], return_counts=True)[1]
                        
                        out_pixels_l = np.unique(stack[:,:i], return_counts=True)[1]
                        out_pixels_r = np.unique(stack[:,i:], return_counts=True)[1]
                        
                        if len(all_pixels_l) < 2 or len(out_pixels_l) < 2 :
                            out_over_all_l = 0
                        else :
                            out_over_all_l = out_pixels_l[1] / all_pixels_l[1]
                        
                        if len(all_pixels_r) < 2 or len(out_pixels_r) < 2 :
                            out_over_all_r = 0
                        else :
                            out_over_all_r = out_pixels_r[1] / all_pixels_r[1]
                        
                        
                        if out_over_all_l*out_over_all_r != 0 :
                            liste.append([z, i, abs(out_over_all_l-out_over_all_r), 
                                         (out_pixels_l[1]+out_pixels_r[1])/(all_pixels_l[1]+all_pixels_r[1])])
                    
                
                    if len(liste) > 0 :
                        tab = np.array(liste)
                        p = np.argmin(tab[:,2])
                        
                        z0, x0 = int(tab[p,0]), int(tab[p,1])
                        z = z_max
                        
                        prop_out_pixels = tab[p,3]
                    
                    else :
                        z += 1
                
                
                # Find z0, the bottom of the groove
                while prop_out_pixels > 0.05 :
                    z0 -= 1
                    
                    xA, xD = x0 + X//2-8, x0 - (X//2-8)
                    zAD = int(z0 + (X//2-8) / np.tan(groove_angle/2))
                    
                    a1 = (zAD - z0) / (xA - x0)
                    b1 = zAD - a1*xA
                
                    a2 = (zAD - z0) / (xD - x0)
                    b2 = zAD - a2*xD
                                    
                    z_grid, x_grid = np.ogrid[:Z, :X]
                    
                    stack = np.where(np.logical_and(z_grid > a1*x_grid+b1, z_grid > a2*x_grid+b2), 0, image[z_grid,j,x_grid])
                    
                    all_pixels = np.unique(image[:,j,:], return_counts=True)[1]
                    out_pixels = np.unique(stack[:,:], return_counts=True)[1]
                    
                    if len(out_pixels) > 1 and len(all_pixels) > 1 :
                        prop_out_pixels = out_pixels[1] / all_pixels[1]
                    else :
                        prop_out_pixels = -1
                
                if prop_out_pixels != -1 :
                    intersect_points.append([z0,j,x0])
                
    else :
        for j in range(0,Y,20) :
            
            pixelsZ, pixelsY, pixelsX = np.nonzero(image[:,j:j+20,:])

            if pixelsZ.size == 0:
                continue
            
            z0 = np.min(pixelsZ)
            
            x0 = int(round( (np.min(pixelsX) + np.max(pixelsX)) / 2 ))
            
            y0 = int(round(j+(pixelsY[np.argmin(pixelsX)]+pixelsY[np.argmax(pixelsX)] / 2)))
            
            intersect_points.append([z0,y0,x0])
            

    return np.array(intersect_points)