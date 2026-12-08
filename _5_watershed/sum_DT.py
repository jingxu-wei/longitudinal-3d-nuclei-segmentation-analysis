from skimage import graph, segmentation
import numpy as np

def sum_DT(binary_img, grayscale_img, its=2):
    """
    Compute a distance map where the cost of moving between two adjacent voxels
    is the sum of their grayscale values shifted by +1.

    Uses skimage's Minimum Cost Path (MCP) algorithm. Seeds are placed on the
    outer boundary of the binary mask.

    Parameters
    ----------
    binary_img : numpy.array (bool or int)
        Binary mask defining the region of interest (nuclei).
    grayscale_img : numpy.array (float or int)
        Grayscale image used to derive the movement cost (grayscale + 1).
    its : int, optional
        Unused parameter kept for interface consistency with DTOCS/WDTOCS
        (default: 2).

    Returns
    -------
    cumulative_costs : numpy.array (float)
        Distance map of the same shape as binary_img. Values are 0 outside the
        mask.
    """
    # Mask representing the surface of the binary image
    surface_mask = segmentation.find_boundaries(binary_img, connectivity=binary_img.ndim, mode='outer') # connectivity 26
    starts = np.argwhere(surface_mask)

    binary_img = binary_img.astype(bool)

    # Modifying the grayscale image to perform the calculation
    weights = grayscale_img.astype(float) + 1.0
    weights[surface_mask] = 0.0
    weights[~binary_img & ~surface_mask] = -1.0
    # skimage MCP documentation specifies that "array elements with infinite or negative costs will simply be ignored"

    # Distance calculation between one point of the surface and all other points at True in the binary image
    # The final distance in the map is the minimal distance calculated for the pixels of the cell
    mcp = graph.MCP(weights, fully_connected=True)
    cumulative_costs, _ = mcp.find_costs(starts=starts)

    cumulative_costs[~binary_img] = 0
    cumulative_costs[np.isinf(cumulative_costs)] = 0

    return cumulative_costs