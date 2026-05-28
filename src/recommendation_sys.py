import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.data_loader import combine_features

class RecommendationEngine:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.df = None
        self.tfidf_matrix = None

    def fit(self, dataframe):
        """
        Fits the TF-IDF vocabulary across the entire structural corpus text matrix.
        """
        self.df = dataframe.copy()
        # Create a unified metadata document string for each row
        self.df['combined_corpus'] = self.df.apply(combine_features, axis=1)
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df['combined_corpus'])

    def get_recommendations(self, user_profile_text, top_n=3):
        """
        Maps a dynamic user preference profile string onto the existing items 
        vocabulary space to extract the Top-N nearest matches.
        """
        if self.tfidf_matrix is None:
            raise ValueError("The engine model must be fitted with data prior to inference.")
        
        # Transform the dynamic user input vector into the identical vocabulary matrix coordinates
        user_vector = self.vectorizer.transform([user_profile_text.lower()])
        
        # Execute mathematical dot-product similarity configurations
        similarity_scores = cosine_similarity(user_vector, self.tfidf_matrix).flatten()
        
        # Extract indices sorted descending by match score
        ranked_indices = similarity_scores.argsort()[::-1]
        
        recommendations = []
        for idx in ranked_indices[:top_n]:
            # Skip items with absolutely zero common contextual vectors
            if similarity_scores[idx] <= 0.0:
                continue
                
            item = self.df.iloc[idx]
            recommendations.append({
                'id': item['Course ID'],
                'title': item['Title'],
                'category': item['Category'],
                'description': item['Description'],
                'tags': item['Tags'],
                'similarity_score': round(float(similarity_scores[idx]) * 100, 2)
            })
            
        return recommendations