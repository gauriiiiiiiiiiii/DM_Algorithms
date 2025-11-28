import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# ------------------------------------------------------
# STEP 0: Generate Large Dataset
# ------------------------------------------------------
np.random.seed(42)
data = np.random.randn(100000, 2) * [5, 2] + [20, -10]

# Split into 10 chunks
chunks = np.array_split(data, 10)

k = 5  # number of clusters

# ------------------------------------------------------
# STEP 1: Initialize clusters using first chunk
# ------------------------------------------------------
first_chunk = chunks[0]
kmeans = KMeans(n_clusters=k).fit(first_chunk)

centroids = kmeans.cluster_centers_

N = np.zeros(k)
SUM = np.zeros((k, 2))
SUMSQ = np.zeros((k, 2))

# Fill N, SUM, SUMSQ
for i, point in enumerate(first_chunk):
    cid = kmeans.labels_[i]
    N[cid] += 1
    SUM[cid] += point
    SUMSQ[cid] += point ** 2


# ------------------------------------------------------
# STEP 2: Process all chunks
# ------------------------------------------------------
def closest_centroid(point, centroids):
    dists = np.linalg.norm(centroids - point, axis=1)
    return np.argmin(dists)

for chunk in chunks[1:]:
    for point in chunk:
        cid = closest_centroid(point, centroids)
        N[cid] += 1
        SUM[cid] += point
        SUMSQ[cid] += point ** 2

    # Update centroids from statistics
    centroids = SUM / N.reshape(-1, 1)


# ------------------------------------------------------
# STEP 3: Final Output
# ------------------------------------------------------
print("\nFinal Centroids:")
print(centroids)

print("\nCluster Sizes:")
print(N)


# ------------------------------------------------------
# STEP 4: Visualization
# ------------------------------------------------------

# Sample only 5000 points for scatter plot
sample_indices = np.random.choice(len(data), 5000, replace=False)
sample_data = data[sample_indices]

# Assign each sample point its cluster based on final centroids
labels = []
for p in sample_data:
    labels.append(closest_centroid(p, centroids))
labels = np.array(labels)

# Plot sampled data
plt.figure(figsize=(8, 6))
scatter = plt.scatter(sample_data[:, 0], sample_data[:, 1], c=labels, s=10, alpha=0.6)

# Plot final centroids
plt.scatter(centroids[:, 0], centroids[:, 1], c='red', s=200, marker='X', label='Centroids')

plt.title("BFR Clustering Visualization")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.grid(True)
plt.show()
