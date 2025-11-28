import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

# 1. Generate dataset
data, _ = make_blobs(n_samples=500, centers=4, n_features=2, cluster_std=0.7)

# 2. Demonstrate effect of random initialization
k = 4
kmeans1 = KMeans(n_clusters=k, init='random').fit(data)
kmeans2 = KMeans(n_clusters=k, init='k-means++').fit(data)

# 3. Plot clustering comparison
plt.figure(figsize=(10,5))
plt.scatter(data[:,0], data[:,1], c=kmeans1.labels_)
plt.title("K-Means with Random Initialization")
plt.show()

plt.scatter(data[:,0], data[:,1], c=kmeans2.labels_)
plt.title("K-Means++ Initialization")
plt.show()

# 4. Elbow Method
SSE = []
K_range = range(1, 11)

for k in K_range:
    km = KMeans(n_clusters=k)
    km.fit(data)
    SSE.append(km.inertia_)

plt.plot(K_range, SSE, marker='o')
plt.xlabel("K")
plt.ylabel("SSE")
plt.title("Elbow Method")
plt.show()
