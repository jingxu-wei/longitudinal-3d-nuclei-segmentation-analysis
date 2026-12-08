import math
import sys
import tifffile

def distance(coord1, coord2):
    """
    Compute the Euclidean distance between two points (2-D or 3-D).

    Parameters
    ----------
    coord1 : array-like
        Coordinates of the first point (length 2 or 3).
    coord2 : array-like
        Coordinates of the second point (same length as coord1).

    Returns
    -------
    distance : float
        Euclidean distance between the two points.
    """
    if len(coord1) != len(coord2) :
        logger.error("coord1 and coord2 must be of the same length")
        sys.exit(1)
    
    else :
        s = 0
        for i in range(len(coord1)) :
            s += (coord1[i]-coord2[i])**2
        
        return math.sqrt(s)