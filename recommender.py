import pickle
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


class ContentBasedRecommender:
    def __init__(self, movies_df, similarity_matrix):
        self.movies_df = movies_df
        self.similarity_matrix = similarity_matrix

        # ربط id بالـ index
        self.id_to_idx = {
            movie_id: idx
            for idx, movie_id in enumerate(movies_df['id'])
        }

    def recommend_by_title(self, title, top_n=5):
        # نبحث عن الفيلم بالاسم
        matches = self.movies_df[
            self.movies_df['title'].str.contains(title, case=False, na=False)
        ]

        if len(matches) == 0:
            return []

        movie_id = matches.iloc[0]['id']
        movie_idx = self.id_to_idx[movie_id]

        # حساب التشابه
        sim_scores = list(enumerate(self.similarity_matrix[movie_idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n+1]

        indices = [i[0] for i in sim_scores]

        # نرجّع title + rating
        return self.movies_df.iloc[indices][
            ['title', 'vote_average']
        ].to_dict(orient='records')

def load_recommender():
    # Load similarity matrix
    with open("model/recommender.pkl", "rb") as f:
        similarity_matrix = pickle.load(f)

    # Load movies data
    movies_df = pd.read_csv("data/tmdb_5000_movies.csv")

    return ContentBasedRecommender(movies_df, similarity_matrix)
