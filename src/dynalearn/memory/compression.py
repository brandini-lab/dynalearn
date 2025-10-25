import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import pairwise_distances_argmin_min


def compress_to_coreset(embeddings: np.ndarray, k: int = 256):
    """Return indices of coreset centers using mini-batch k-means."""
    if len(embeddings) <= k:
        return np.arange(len(embeddings))
    kmeans = MiniBatchKMeans(n_clusters=k, batch_size=1024, n_init=3)
    kmeans.fit(embeddings)
    centers = kmeans.cluster_centers_
    closest, _ = pairwise_distances_argmin_min(centers, embeddings)
    return closest
