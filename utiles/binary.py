from _5_watershed import local_grayscale_watershed
import numpy as np
from skimage import feature, segmentation,filters
from sklearn.cluster import KMeans


def binary(image, method='otsu'):

    if method in ['otsu', 'yen', 'li', 'minimum']:
    
        if method == 'otsu':
            threshold_value = filters.threshold_otsu(image)
        elif method == 'yen':
            threshold_value = filters.threshold_yen(image)
        elif method == 'li':
            threshold_value = filters.threshold_li(image)
        elif method == 'minimum':
            threshold_value = filters.threshold_minimum(image)
        binary_image = image > threshold_value

    elif method == 'kmeans':
        original_shape = image.shape
        pixels = image.reshape(-1, 1).astype(np.float32)
        kmeans = KMeans(
            n_clusters=3,
            init="k-means++",
            n_init=10,
            random_state=42,
            )
        cluster_labels_flat = kmeans.fit_predict(pixels)
        cluster_centers = kmeans.cluster_centers_.flatten()
        nucleus_cluster_id = int(np.argmax(cluster_centers))
        binary_image = (cluster_labels_flat == nucleus_cluster_id).reshape(original_shape)
    else:
        raise ValueError("Unsupported method. Use 'otsu', 'yen', 'li', 'minimum', or 'kmeans'.")

    
    return binary_image