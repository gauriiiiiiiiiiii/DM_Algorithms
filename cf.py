import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------
# Step 1: Create User-Item Matrix
# -------------------------------

data = {
    'User': ['U1','U1','U2','U2','U3','U3','U4'],
    'Item': ['I1','I2','I1','I3','I2','I3','I1'],
    'Rating': [5,3,4,2,4,5,3]
}

df = pd.DataFrame(data)
matrix = df.pivot_table(values='Rating', index='User', columns='Item').fillna(0)
print("User-Item Matrix:\n", matrix)

# ---------------------------------
# Step 2: Compute User Similarities
# ---------------------------------

similarity = cosine_similarity(matrix)
similarity_df = pd.DataFrame(similarity, index=matrix.index, columns=matrix.index)
print("\nUser Similarity Matrix:\n", similarity_df)

# ----------------------------------------------------
# Step 3: Predict missing ratings using User CF method
# ----------------------------------------------------

def predict_rating(user, item):
    user_index = matrix.index.tolist().index(user)
    
    # Similarity vector for the target user
    sim_scores = similarity[user_index]
    
    # Ratings for the selected item
    item_ratings = matrix[item].values
    
    # Weighted sum of ratings
    numerator = np.dot(sim_scores, item_ratings)
    denominator = np.sum(np.abs(sim_scores))
    
    return numerator / denominator if denominator != 0 else 0

# Predict ratings for all zero entries
pred_matrix = matrix.copy()

for user in matrix.index:
    for item in matrix.columns:
        if matrix.loc[user, item] == 0:
            pred_matrix.loc[user, item] = predict_rating(user, item)

print("\nPredicted Rating Matrix:\n", pred_matrix)

# -----------------------------------------
# Step 4: Generate Top-3 Recommendations
# -----------------------------------------

def top_3_recommendations(user):
    user_ratings = pred_matrix.loc[user]
    already_rated = matrix.loc[user]
    
    # Only consider items the user has not rated originally
    recommendations = user_ratings[already_rated == 0].sort_values(ascending=False)
    
    return recommendations.head(3)

print("\nTop-3 Recommendations:")
for user in matrix.index:
    print(f"{user} → {list(top_3_recommendations(user).index)}")
