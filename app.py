from flask import Flask, request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Same dataset
movies = pd.DataFrame({
    "title": ["Avengers", "Batman", "Titanic", "Inception", "Frozen"],
    "genre": ["action sci-fi superhero",
              "action crime superhero",
              "romance drama tragedy",
              "sci-fi thriller mind-bending",
              "animation family fantasy"]
})

tfidf = TfidfVectorizer(stop_words='english')
matrix = tfidf.fit_transform(movies["genre"])
similarity = cosine_similarity(matrix)

def recommend(movie):
    idx = movies[movies["title"] == movie].index[0]
    scores = list(enumerate(similarity[idx]))
    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)

    return [movies.iloc[i[0]]["title"] for i in sorted_scores[1:4]]

@app.route("/")
def home():
    return "Movie Recommendation System Running"

@app.route("/recommend")
def get_recommendation():
    movie = request.args.get("movie")
    result = recommend(movie)
    return {"recommendations": result}

if __name__ == "__main__":
    app.run(debug=True)