import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------
# Page Configuration
# ---------------------------
st.set_page_config(
    page_title="Telugu Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

# ---------------------------
# Custom CSS
# ---------------------------
st.markdown("""
<style>

.stApp {
    background: linear-gradient(to right, #141E30, #243B55);
}

h1 {
    color: #FFD700;
    text-align: center;
    font-size: 45px;
}

.stButton > button {
    background-color: #FF4B4B;
    color: white;
    border-radius: 12px;
    height: 3em;
    width: 100%;
    font-size: 18px;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #FF6B6B;
    color: white;
}

.movie-card {
    background-color: #1E293B;
    padding: 20px;
    border-radius: 15px;
    margin-bottom: 20px;
    box-shadow: 0px 0px 15px rgba(255,255,255,0.2);
}

.rating {
    color: gold;
    font-weight: bold;
    font-size: 18px;
}

.genre {
    color: cyan;
    font-weight: bold;
}

.year {
    color: lightgreen;
    font-weight: bold;
}

.overview {
    color: white;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------
# Title
# ---------------------------
st.markdown("""
<h1>🎬 Telugu Movie Recommendation System</h1>
""", unsafe_allow_html=True)

st.markdown(
    "<h4 style='text-align:center;color:white;'>Get Similar Telugu Movie Recommendations Based on Genre</h4>",
    unsafe_allow_html=True
)

# ---------------------------
# Load Dataset
# ---------------------------
movies = pd.read_csv("TeluguMovies_dataset.csv")

movies = movies[['Movie', 'Genre', 'Overview', 'Year', 'Rating']]

movies.dropna(inplace=True)

# ---------------------------
# Feature Extraction
# ---------------------------
cv = CountVectorizer(stop_words='english')

genre_matrix = cv.fit_transform(movies['Genre'])

similarity = cosine_similarity(genre_matrix)

# ---------------------------
# Recommendation Function
# ---------------------------
def recommend(movie_name):

    movie_index = movies[
        movies['Movie'].str.lower() == movie_name.lower()
    ].index

    if len(movie_index) == 0:
        return pd.DataFrame()

    movie_index = movie_index[0]

    distances = similarity[movie_index]

    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommended_movies = []

    for movie in movie_list:
        recommended_movies.append(
            movies.iloc[movie[0]]
        )

    return pd.DataFrame(recommended_movies)

# ---------------------------
# Movie Selection
# ---------------------------
selected_movie = st.selectbox(
    "🎥 Select a Telugu Movie",
    movies['Movie'].sort_values().unique()
)

# ---------------------------
# Recommendation Button
# ---------------------------
if st.button("🚀 Recommend Movies"):

    recommendations = recommend(selected_movie)

    if recommendations.empty:
        st.error("Movie not found!")
    else:

        st.success("Top Recommended Movies")

        for _, row in recommendations.iterrows():

            st.markdown(f"""
            <div class="movie-card">

            <h2 style="color:#FFD700;">
            🎬 {row['Movie']}
            </h2>

            <p class="rating">
            ⭐ Rating: {row['Rating']}
            </p>

            <p class="year">
            📅 Year: {row['Year']}
            </p>

            <p class="genre">
            🎭 Genre: {row['Genre']}
            </p>

            <p class="overview">
            📝 {row['Overview']}
            </p>

            </div>
            """,
            unsafe_allow_html=True)

# ---------------------------
# Dataset Preview
# ---------------------------
with st.expander("📊 View Dataset"):
    st.dataframe(movies)