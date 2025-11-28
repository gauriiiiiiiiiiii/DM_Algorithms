import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.datasets import make_blobs

# ---------------------------------------------
# 1. Dataset Generation
# ---------------------------------------------
X, y = make_blobs(n_samples=30, centers=3, cluster_std=0.60, random_state=0)

plt.scatter(X[:, 0], X[:, 1], s=50)
plt.title("Synthetic Dataset")
plt.show()

# ---------------------------------------------
# 2. Hierarchical Clustering Using Linkage
# linkage methods: 'single', 'complete', 'average'
# ---------------------------------------------
Z_single = linkage(X, method='single')
Z_complete = linkage(X, method='complete')
Z_average = linkage(X, method='average')

# ---------------------------------------------
# 3. Dendrogram
# ---------------------------------------------
plt.figure(figsize=(10, 6))
plt.title("Dendrogram (Single Linkage)")
dendrogram(Z_single)
plt.show()

plt.figure(figsize=(10, 6))
plt.title("Dendrogram (Complete Linkage)")
dendrogram(Z_complete)
plt.show()

plt.figure(figsize=(10, 6))
plt.title("Dendrogram (Average Linkage)")
dendrogram(Z_average)
plt.show()
