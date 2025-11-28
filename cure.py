import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from scipy.spatial.distance import cdist

# -----------------------------
# Step 1: Generate irregular dataset
# -----------------------------
X, _ = make_blobs(n_samples=300, centers=3, cluster_std=[1.0, 2.5, 0.5], random_state=42)

# Add noise / outliers
outliers = np.random.uniform(low=-10, high=10, size=(15, 2))
X = np.vstack((X, outliers))

# -----------------------------
# Helper functions
# -----------------------------

def get_representative_points(cluster_points, num_repr=5):
    """Selects k farthest points from centroid as representative points."""
    centroid = np.mean(cluster_points, axis=0)
    distances = cdist(cluster_points, [centroid]).flatten()
    rep_indices = distances.argsort()[-num_repr:]
    return cluster_points[rep_indices], centroid

def shrink_points(representatives, centroid, alpha=0.3):
    """Shrink representative points toward centroid."""
    return representatives - alpha * (representatives - centroid)

def cluster_distance(clusterA, clusterB):
    """Compute minimum distance between representative points of two clusters."""
    return np.min(cdist(clusterA["repr"], clusterB["repr"]))

# -----------------------------
# Step 2: Initialize each point as a cluster
# -----------------------------
clusters = []
for x in X:
    clusters.append({
        "points": np.array([x]),
        "repr": np.array([x]),  # one representative initially
        "centroid": x
    })

# -----------------------------
# Step 3: CURE Hierarchical Merging
# -----------------------------
TARGET_CLUSTERS = 3
NUM_REPR = 8     # number of representative points per cluster
SHRINK_ALPHA = 0.3

while len(clusters) > TARGET_CLUSTERS:

    # Compute pairwise distances
    min_dist = float("inf")
    merge_a, merge_b = None, None

    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            d = cluster_distance(clusters[i], clusters[j])
            if d < min_dist:
                min_dist = d
                merge_a, merge_b = i, j

    # Merge clusters
    merged_points = np.vstack((clusters[merge_a]["points"], clusters[merge_b]["points"]))
    
    # Compute representatives
    repr_points, centroid = get_representative_points(merged_points, num_repr=NUM_REPR)
    repr_points = shrink_points(repr_points, centroid, SHRINK_ALPHA)

    # Create new merged cluster
    new_cluster = {
        "points": merged_points,
        "repr": repr_points,
        "centroid": centroid
    }

    # Remove the merged clusters
    clusters.pop(max(merge_a, merge_b))
    clusters.pop(min(merge_a, merge_b))

    # Add new cluster
    clusters.append(new_cluster)

# -----------------------------
# Step 4: Plot final clusters
# -----------------------------
colors = ['red', 'blue', 'green', 'purple', 'orange', 'brown']

plt.figure(figsize=(8,6))

for i, cluster in enumerate(clusters):
    plt.scatter(cluster["points"][:,0], cluster["points"][:,1],
                color=colors[i % len(colors)], label=f"Cluster {i+1}")
    
    # plot representatives
    plt.scatter(cluster["repr"][:,0], cluster["repr"][:,1],
                color='black', marker='x', s=80)

plt.title("CURE Clustering Result")
plt.legend()
plt.show()
