import numpy as np

def merge_cubes(treated_nucleus, coords, original_shape):
    total_enhanced_nucleus = np.zeros(original_shape, dtype=np.float64)
    for cube, (z0, y0, x0) in zip(treated_nucleus, coords):
        z1 = z0 + cube.shape[0]
        y1 = y0 + cube.shape[1]
        x1 = x0 + cube.shape[2]
        total_enhanced_nucleus[z0:z1, y0:y1, x0:x1] = cube
    return total_enhanced_nucleus