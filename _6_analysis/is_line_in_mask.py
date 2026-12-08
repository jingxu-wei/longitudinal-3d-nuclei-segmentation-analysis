import numpy as np


def is_line_in_mask(p1, p2, mask):

    dist = np.linalg.norm(p1 - p2)
    
    num_samples = int(dist)
    t = np.linspace(0, 1, num_samples)
    line_points = p1 + t[:, np.newaxis] * (p2 - p1)
    
    indices = np.round(line_points).astype(int)
    
    indices[:, 0] = np.clip(indices[:, 0], 0, mask.shape[0]-1)
    indices[:, 1] = np.clip(indices[:, 1], 0, mask.shape[1]-1)
    indices[:, 2] = np.clip(indices[:, 2], 0, mask.shape[2]-1)
    
    return np.all(mask[indices[:, 0], indices[:, 1], indices[:, 2]])
