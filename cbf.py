import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# -----------------------------------
# Step 1: Create the Item Dataset
# -----------------------------------
data = {
    'Movie': ['Inception', 'Interstellar', 'The Dark Knight', 'Titanic', 'The Notebook'],
    'Features': [
        'sci-fi dream thriller leonardo dicaprio christopher nolan',
        'space sci-fi drama matthew mcconaughey christopher nolan',
        'action thriller joker christian bale christopher nolan',
        'romance drama ship leonardo dicaprio kate winslet',
        'romance drama love ryan gosling rachel mcadams'
    ]
}

df = pd.DataFrame(data)
print("Movie Dataset:\n", df)

# -----------------------------------
# Step 2: Create the User Profile
# -----------------------------------
# Assume the user likes these 2 movies
liked_movies = ['Inception', 'Titanic']
liked_data = df[df['Movie'].isin(liked_movies)]

# -----------------------------------
# Step 3: Vectorize using TF-IDF
# -----------------------------------
tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(df['Features'])

# Get vectors of liked movies
mask = df['Movie'].isin(liked_movies).to_numpy()
liked_vectors = tfidf_matrix[mask]

# User profile = average vector of liked movies
user_profile = liked_vectors.mean(axis=0)
user_profile = np.asarray(user_profile)   # Convert from np.matrix to ndarray

# -----------------------------------
# Step 4: Calculate Similarity
# -----------------------------------
similarity_scores = cosine_similarity(user_profile, tfidf_matrix).flatten()

df['Similarity'] = similarity_scores

# Sort by similarity
recommendations = df.sort_values(by='Similarity', ascending=False)

# Exclude already liked movies
recommendations = recommendations[~recommendations['Movie'].isin(liked_movies)]

# -----------------------------------
# Step 5: Display Top-3 Recommendations
# -----------------------------------
print("\nTop 3 Recommended Movies:")
print(recommendations.head(3)[['Movie', 'Similarity']])
