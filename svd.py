import numpy as np

# Step 1: Define the matrix
A = np.array([[4, 1],
              [3, 2],
              [2, 3]])

# Step 2: Perform SVD
U, S, VT = np.linalg.svd(A)

# Step 3: Convert S to Sigma matrix
Sigma = np.zeros((A.shape[0], A.shape[1]))
np.fill_diagonal(Sigma, S)

# Step 4: Reconstruct A
A_reconstructed = U @ Sigma @ VT

# Display results
print("Original Matrix A:\n", A)
print("\nU Matrix:\n", U)
print("\nSingular Values (S):\n", S)
print("\nSigma Matrix:\n", Sigma)
print("\nV Transpose Matrix (V^T):\n", VT)
print("\nReconstructed Matrix A:\n", A_reconstructed)
