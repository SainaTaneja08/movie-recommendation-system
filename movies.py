import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Dataset
movies = pd.DataFrame({
    "title": ["Avengers", "Batman", "Titanic", "Inception", "Frozen"],
    "genre": ["action sci-fi superhero",
              "action crime superhero",
              "romance drama tragedy",
              "sci-fi thriller mind-bending",
              "animation family fantasy"]
})

# Vectorization
tfidf = TfidfVectorizer()
matrix = tfidf.fit_transform(movies["genre"])

# Similarity
cosine_sim = cosine_similarity(matrix)

# Function
def recommend(movie):
    movie = movie.strip()  # removes extra spaces

    if movie not in movies["title"].values:
        print("Movie not found")
        return

    idx = movies[movies["title"] == movie].index[0]

    scores = list(enumerate(cosine_sim[idx]))
    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print("\nRecommendations for:", movie)
    for i in sorted_scores[1:4]:
        print(movies.iloc[i[0]]["title"])

# INPUT
print("Available movies:", list(movies["title"]))
user_input = input("Enter movie name exactly: ")

recommend(user_input)
