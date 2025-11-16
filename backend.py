from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
import json
from datetime import datetime
import random

app = Flask(__name__)
CORS(app)

# ==================== REINFORCEMENT LEARNING MODEL ====================

class ThompsonSamplingRecommender:
    """
    Thompson Sampling Multi-Armed Bandit for Movie Recommendations
    Each movie is an "arm" and we learn which movies to recommend based on user feedback
    """
    def __init__(self, n_movies):
        self.n_movies = n_movies
        # Beta distribution parameters: alpha (successes) and beta (failures)
        self.alpha = np.ones(n_movies)  # Prior: alpha = 1
        self.beta = np.ones(n_movies)   # Prior: beta = 1
        self.total_recommendations = np.zeros(n_movies)
        self.total_rewards = np.zeros(n_movies)
        
    def select_movies(self, candidate_movies, n_select=10):
        """
        Select movies using Thompson Sampling
        Sample from Beta distribution for each movie and select top N
        """
        if len(candidate_movies) == 0:
            return []
        
        # Sample from beta distribution for each candidate movie
        theta_samples = np.array([
            np.random.beta(self.alpha[movie_idx], self.beta[movie_idx])
            for movie_idx in candidate_movies
        ])
        
        # Select top N movies based on sampled values
        n_select = min(n_select, len(candidate_movies))
        top_indices = np.argsort(theta_samples)[-n_select:][::-1]
        selected_movies = [candidate_movies[i] for i in top_indices]
        
        return selected_movies
    
    def update(self, movie_idx, reward):
        """
        Update the model based on user feedback
        reward: 1 if user liked (rating >= 4), 0 otherwise
        """
        self.total_recommendations[movie_idx] += 1
        self.total_rewards[movie_idx] += reward
        
        if reward > 0:
            self.alpha[movie_idx] += reward
        else:
            self.beta[movie_idx] += (1 - reward)
    
    def get_confidence(self, movie_idx):
        """
        Get confidence score for a movie (expected value of beta distribution)
        """
        return self.alpha[movie_idx] / (self.alpha[movie_idx] + self.beta[movie_idx])


class ContextualBandit:
    """
    Contextual Bandit that considers user preferences as context
    Uses Linear UCB algorithm
    """
    def __init__(self, n_features):
        self.n_features = n_features
        self.A = {}  # Design matrix A for each movie
        self.b = {}  # Response vector b for each movie
        self.alpha = 0.5  # Exploration parameter
        
    def get_movie_params(self, movie_id):
        """Initialize parameters for a movie if not exists"""
        if movie_id not in self.A:
            self.A[movie_id] = np.identity(self.n_features)
            self.b[movie_id] = np.zeros(self.n_features)
        return self.A[movie_id], self.b[movie_id]
    
    def predict_reward(self, movie_id, context):
        """Predict reward with upper confidence bound"""
        A, b = self.get_movie_params(movie_id)
        A_inv = np.linalg.inv(A)
        theta = A_inv.dot(b)
        
        # UCB = expected reward + exploration bonus
        expected_reward = theta.dot(context)
        uncertainty = self.alpha * np.sqrt(context.dot(A_inv).dot(context))
        ucb = expected_reward + uncertainty
        
        return ucb, expected_reward
    
    def update(self, movie_id, context, reward):
        """Update model parameters based on user feedback"""
        A, b = self.get_movie_params(movie_id)
        self.A[movie_id] = A + np.outer(context, context)
        self.b[movie_id] = b + reward * context


# ==================== MOVIE DATASET ====================

MOVIE_DATASET = [
    {"id": 1, "title": "Inception", "language": "English", "genre": "Sci-Fi", "rating": 8.8, "duration": 148, "cast": "Leonardo DiCaprio", "year": 2010, "director": "Christopher Nolan"},
    {"id": 2, "title": "The Dark Knight", "language": "English", "genre": "Action", "rating": 9.0, "duration": 152, "cast": "Christian Bale", "year": 2008, "director": "Christopher Nolan"},
    {"id": 3, "title": "Interstellar", "language": "English", "genre": "Sci-Fi", "rating": 8.7, "duration": 169, "cast": "Matthew McConaughey", "year": 2014, "director": "Christopher Nolan"},
    {"id": 4, "title": "The Shawshank Redemption", "language": "English", "genre": "Drama", "rating": 9.3, "duration": 142, "cast": "Tim Robbins", "year": 1994, "director": "Frank Darabont"},
    {"id": 5, "title": "Pulp Fiction", "language": "English", "genre": "Crime", "rating": 8.9, "duration": 154, "cast": "John Travolta", "year": 1994, "director": "Quentin Tarantino"},
    {"id": 6, "title": "The Matrix", "language": "English", "genre": "Sci-Fi", "rating": 8.7, "duration": 136, "cast": "Keanu Reeves", "year": 1999, "director": "Wachowski Brothers"},
    {"id": 7, "title": "Forrest Gump", "language": "English", "genre": "Drama", "rating": 8.8, "duration": 142, "cast": "Tom Hanks", "year": 1994, "director": "Robert Zemeckis"},
    {"id": 8, "title": "Fight Club", "language": "English", "genre": "Drama", "rating": 8.8, "duration": 139, "cast": "Brad Pitt", "year": 1999, "director": "David Fincher"},
    
    {"id": 9, "title": "3 Idiots", "language": "Hindi", "genre": "Comedy", "rating": 8.4, "duration": 170, "cast": "Aamir Khan", "year": 2009, "director": "Rajkumar Hirani"},
    {"id": 10, "title": "Dangal", "language": "Hindi", "genre": "Drama", "rating": 8.3, "duration": 161, "cast": "Aamir Khan", "year": 2016, "director": "Nitesh Tiwari"},
    {"id": 11, "title": "Pathaan", "language": "Hindi", "genre": "Action", "rating": 7.5, "duration": 146, "cast": "Shah Rukh Khan", "year": 2023, "director": "Siddharth Anand"},
    {"id": 12, "title": "Jawan", "language": "Hindi", "genre": "Thriller", "rating": 7.2, "duration": 169, "cast": "Shah Rukh Khan", "year": 2023, "director": "Atlee"},
    {"id": 13, "title": "PK", "language": "Hindi", "genre": "Comedy", "rating": 8.1, "duration": 153, "cast": "Aamir Khan", "year": 2014, "director": "Rajkumar Hirani"},
    {"id": 14, "title": "Bajrangi Bhaijaan", "language": "Hindi", "genre": "Drama", "rating": 8.0, "duration": 163, "cast": "Salman Khan", "year": 2015, "director": "Kabir Khan"},
    
    {"id": 15, "title": "RRR", "language": "Telugu", "genre": "Action", "rating": 7.9, "duration": 187, "cast": "Ram Charan", "year": 2022, "director": "S.S. Rajamouli"},
    {"id": 16, "title": "Baahubali: The Beginning", "language": "Telugu", "genre": "Action", "rating": 8.0, "duration": 159, "cast": "Prabhas", "year": 2015, "director": "S.S. Rajamouli"},
    {"id": 17, "title": "Baahubali 2: The Conclusion", "language": "Telugu", "genre": "Action", "rating": 8.2, "duration": 167, "cast": "Prabhas", "year": 2017, "director": "S.S. Rajamouli"},
    {"id": 18, "title": "Arjun Reddy", "language": "Telugu", "genre": "Drama", "rating": 8.1, "duration": 182, "cast": "Vijay Deverakonda", "year": 2017, "director": "Sandeep Reddy Vanga"},
    {"id": 19, "title": "Rangasthalam", "language": "Telugu", "genre": "Drama", "rating": 8.2, "duration": 179, "cast": "Ram Charan", "year": 2018, "director": "Sukumar"},
    {"id": 20, "title": "Ala Vaikunthapurramuloo", "language": "Telugu", "genre": "Action", "rating": 7.3, "duration": 165, "cast": "Allu Arjun", "year": 2020, "director": "Trivikram Srinivas"},
    
    {"id": 21, "title": "Vikram", "language": "Tamil", "genre": "Action", "rating": 8.3, "duration": 174, "cast": "Kamal Haasan", "year": 2022, "director": "Lokesh Kanagaraj"},
    {"id": 22, "title": "Ponniyin Selvan: I", "language": "Tamil", "genre": "Drama", "rating": 7.6, "duration": 167, "cast": "Vikram", "year": 2022, "director": "Mani Ratnam"},
    {"id": 23, "title": "Master", "language": "Tamil", "genre": "Action", "rating": 7.4, "duration": 179, "cast": "Vijay", "year": 2021, "director": "Lokesh Kanagaraj"},
    {"id": 24, "title": "Enthiran", "language": "Tamil", "genre": "Sci-Fi", "rating": 7.1, "duration": 155, "cast": "Rajinikanth", "year": 2010, "director": "Shankar"},
    {"id": 25, "title": "Kabali", "language": "Tamil", "genre": "Action", "rating": 6.1, "duration": 153, "cast": "Rajinikanth", "year": 2016, "director": "Pa. Ranjith"},
    
    {"id": 26, "title": "K.G.F: Chapter 2", "language": "Kannada", "genre": "Action", "rating": 8.4, "duration": 168, "cast": "Yash", "year": 2022, "director": "Prashanth Neel"},
    {"id": 27, "title": "K.G.F: Chapter 1", "language": "Kannada", "genre": "Action", "rating": 8.2, "duration": 156, "cast": "Yash", "year": 2018, "director": "Prashanth Neel"},
    {"id": 28, "title": "Salaar", "language": "Kannada", "genre": "Action", "rating": 7.8, "duration": 175, "cast": "Prabhas", "year": 2023, "director": "Prashanth Neel"},
    {"id": 29, "title": "Kantara", "language": "Kannada", "genre": "Thriller", "rating": 8.2, "duration": 148, "cast": "Rishab Shetty", "year": 2022, "director": "Rishab Shetty"},
    
    {"id": 30, "title": "Drishyam", "language": "Malayalam", "genre": "Thriller", "rating": 8.6, "duration": 150, "cast": "Mohanlal", "year": 2013, "director": "Jeethu Joseph"},
    {"id": 31, "title": "Premam", "language": "Malayalam", "genre": "Romance", "rating": 8.3, "duration": 156, "cast": "Nivin Pauly", "year": 2015, "director": "Alphonse Puthren"},
    {"id": 32, "title": "Bangalore Days", "language": "Malayalam", "genre": "Drama", "rating": 8.3, "duration": 172, "cast": "Dulquer Salmaan", "year": 2014, "director": "Anjali Menon"},
    
    {"id": 33, "title": "Parasite", "language": "Korean", "genre": "Thriller", "rating": 8.5, "duration": 132, "cast": "Song Kang-ho", "year": 2019, "director": "Bong Joon-ho"},
    {"id": 34, "title": "Train to Busan", "language": "Korean", "genre": "Horror", "rating": 7.6, "duration": 118, "cast": "Gong Yoo", "year": 2016, "director": "Yeon Sang-ho"},
    {"id": 35, "title": "Oldboy", "language": "Korean", "genre": "Thriller", "rating": 8.4, "duration": 120, "cast": "Choi Min-sik", "year": 2003, "director": "Park Chan-wook"},
    
    {"id": 36, "title": "Spirited Away", "language": "Japanese", "genre": "Animation", "rating": 8.6, "duration": 125, "cast": "Rumi Hiiragi", "year": 2001, "director": "Hayao Miyazaki"},
    {"id": 37, "title": "Your Name", "language": "Japanese", "genre": "Animation", "rating": 8.4, "duration": 106, "cast": "Ryunosuke Kamiki", "year": 2016, "director": "Makoto Shinkai"},
    {"id": 38, "title": "Seven Samurai", "language": "Japanese", "genre": "Action", "rating": 8.6, "duration": 207, "cast": "Toshiro Mifune", "year": 1954, "director": "Akira Kurosawa"},
    
    {"id": 39, "title": "Amélie", "language": "French", "genre": "Romance", "rating": 8.3, "duration": 122, "cast": "Audrey Tautou", "year": 2001, "director": "Jean-Pierre Jeunet"},
    {"id": 40, "title": "The Intouchables", "language": "French", "genre": "Comedy", "rating": 8.5, "duration": 112, "cast": "François Cluzet", "year": 2011, "director": "Olivier Nakache"},
    
    {"id": 41, "title": "Pan's Labyrinth", "language": "Spanish", "genre": "Fantasy", "rating": 8.2, "duration": 118, "cast": "Ivana Baquero", "year": 2006, "director": "Guillermo del Toro"},
    {"id": 42, "title": "The Secret in Their Eyes", "language": "Spanish", "genre": "Crime", "rating": 8.2, "duration": 129, "cast": "Ricardo Darín", "year": 2009, "director": "Juan José Campanella"},
    
    {"id": 43, "title": "Avengers: Endgame", "language": "English", "genre": "Action", "rating": 8.4, "duration": 181, "cast": "Robert Downey Jr.", "year": 2019, "director": "Russo Brothers"},
    {"id": 44, "title": "The Lord of the Rings: The Return of the King", "language": "English", "genre": "Fantasy", "rating": 9.0, "duration": 201, "cast": "Elijah Wood", "year": 2003, "director": "Peter Jackson"},
    {"id": 45, "title": "Gladiator", "language": "English", "genre": "Action", "rating": 8.5, "duration": 155, "cast": "Russell Crowe", "year": 2000, "director": "Ridley Scott"},
    {"id": 46, "title": "The Silence of the Lambs", "language": "English", "genre": "Thriller", "rating": 8.6, "duration": 118, "cast": "Jodie Foster", "year": 1991, "director": "Jonathan Demme"},
    {"id": 47, "title": "Saving Private Ryan", "language": "English", "genre": "War", "rating": 8.6, "duration": 169, "cast": "Tom Hanks", "year": 1998, "director": "Steven Spielberg"},
    {"id": 48, "title": "The Godfather", "language": "English", "genre": "Crime", "rating": 9.2, "duration": 175, "cast": "Marlon Brando", "year": 1972, "director": "Francis Ford Coppola"},
    {"id": 49, "title": "The Green Mile", "language": "English", "genre": "Drama", "rating": 8.6, "duration": 189, "cast": "Tom Hanks", "year": 1999, "director": "Frank Darabont"},
    {"id": 50, "title": "Schindler's List", "language": "English", "genre": "Drama", "rating": 9.0, "duration": 195, "cast": "Liam Neeson", "year": 1993, "director": "Steven Spielberg"},
]

# Initialize RL models
thompson_sampler = ThompsonSamplingRecommender(len(MOVIE_DATASET))
contextual_bandit = ContextualBandit(n_features=10)

# ==================== HELPER FUNCTIONS ====================

def extract_user_context(preferences):
    """
    Convert user preferences into a feature vector for contextual bandit
    """
    context = np.zeros(10)
    
    # Feature 1-3: Language preferences (one-hot encoding of top 3 languages)
    languages = ['English', 'Hindi', 'Telugu']
    for i, lang in enumerate(languages):
        if lang in preferences.get('languages', []):
            context[i] = 1
    
    # Feature 4-6: Genre preferences (one-hot encoding of top 3 genres)
    genres = ['Action', 'Drama', 'Sci-Fi']
    for i, genre in enumerate(genres):
        if genre in preferences.get('genres', []):
            context[3 + i] = 1
    
    # Feature 7: Normalized minimum rating (0-1)
    context[6] = preferences.get('minRating', 0) / 10.0
    
    # Feature 8: Normalized max duration (0-1)
    context[7] = min(preferences.get('maxDuration', 180) / 240.0, 1.0)
    
    # Feature 9-10: Random exploration features
    context[8:10] = np.random.rand(2) * 0.1
    
    return context

def filter_movies(preferences):
    """Filter movies based on user preferences"""
    filtered = []
    
    for movie in MOVIE_DATASET:
        # Check language
        if preferences.get('languages') and movie['language'] not in preferences['languages']:
            continue
        
        # Check genre
        if preferences.get('genres') and movie['genre'] not in preferences['genres']:
            continue
        
        # Check rating
        if movie['rating'] < preferences.get('minRating', 0):
            continue
        
        # Check duration
        if movie['duration'] > preferences.get('maxDuration', 240):
            continue
        
        filtered.append(movie)
    
    return filtered

# ==================== API ENDPOINTS ====================

@app.route('/api/recommend', methods=['POST'])
def get_recommendations():
    """
    Get movie recommendations using RL algorithms
    """
    try:
        data = request.json
        preferences = data.get('preferences', {})
        n_recommendations = data.get('n_recommendations', 10)
        
        # Filter movies based on preferences
        candidate_movies = filter_movies(preferences)
        
        if not candidate_movies:
            return jsonify({
                'success': True,
                'recommendations': [],
                'message': 'No movies match your preferences'
            })
        
        # Get user context for contextual bandit
        user_context = extract_user_context(preferences)
        
        # Get movie indices
        candidate_indices = [m['id'] - 1 for m in candidate_movies]
        
        # Use Thompson Sampling to select movies
        selected_indices = thompson_sampler.select_movies(
            candidate_indices, 
            n_select=min(n_recommendations, len(candidate_indices))
        )
        
        # Get selected movies and calculate scores
        recommendations = []
        for idx in selected_indices:
            movie = MOVIE_DATASET[idx].copy()
            
            # Get confidence from Thompson Sampling
            ts_confidence = thompson_sampler.get_confidence(idx)
            
            # Get UCB score from Contextual Bandit
            ucb_score, expected_reward = contextual_bandit.predict_reward(idx, user_context)
            
            # Combine scores
            movie['confidence'] = float((ts_confidence + expected_reward) / 2)
            movie['ts_confidence'] = float(ts_confidence)
            movie['ucb_score'] = float(ucb_score)
            movie['expected_reward'] = float(expected_reward)
            
            recommendations.append(movie)
        
        # Sort by confidence
        recommendations.sort(key=lambda x: x['confidence'], reverse=True)
        
        return jsonify({
            'success': True,
            'recommendations': recommendations,
            'total_candidates': len(candidate_movies),
            'algorithm': 'Thompson Sampling + Contextual Bandit (LinUCB)'
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/feedback', methods=['POST'])
def record_feedback():
    """
    Record user feedback to update RL models
    """
    try:
        data = request.json
        movie_id = data.get('movie_id')
        rating = data.get('rating')  # 1-5 stars
        preferences = data.get('preferences', {})
        
        if movie_id is None or rating is None:
            return jsonify({
                'success': False,
                'error': 'movie_id and rating are required'
            }), 400
        
        movie_idx = movie_id - 1
        
        # Convert rating to reward (1 if rating >= 4, 0 otherwise)
        reward = 1.0 if rating >= 4 else 0.0
        
        # Update Thompson Sampling
        thompson_sampler.update(movie_idx, reward)
        
        # Update Contextual Bandit
        user_context = extract_user_context(preferences)
        contextual_bandit.update(movie_idx, user_context, reward)
        
        return jsonify({
            'success': True,
            'message': 'Feedback recorded successfully',
            'movie_id': movie_id,
            'reward': reward,
            'new_confidence': float(thompson_sampler.get_confidence(movie_idx))
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """
    Get statistics about the RL model
    """
    try:
        stats = {
            'total_movies': len(MOVIE_DATASET),
            'thompson_sampling': {
                'total_recommendations': int(thompson_sampler.total_recommendations.sum()),
                'total_rewards': int(thompson_sampler.total_rewards.sum()),
                'average_reward': float(thompson_sampler.total_rewards.sum() / 
                                      max(thompson_sampler.total_recommendations.sum(), 1)),
                'top_movies': []
            },
            'contextual_bandit': {
                'movies_learned': len(contextual_bandit.A)
            }
        }
        
        # Get top 10 movies by confidence
        confidences = [thompson_sampler.get_confidence(i) for i in range(len(MOVIE_DATASET))]
        top_indices = np.argsort(confidences)[-10:][::-1]
        
        for idx in top_indices:
            if thompson_sampler.total_recommendations[idx] > 0:
                movie = MOVIE_DATASET[idx]
                stats['thompson_sampling']['top_movies'].append({
                    'title': movie['title'],
                    'confidence': float(confidences[idx]),
                    'recommendations': int(thompson_sampler.total_recommendations[idx]),
                    'rewards': int(thompson_sampler.total_rewards[idx])
                })
        
        return jsonify({
            'success': True,
            'stats': stats
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/movies', methods=['GET'])
def get_all_movies():
    """Get all movies in the dataset"""
    return jsonify({
        'success': True,
        'movies': MOVIE_DATASET,
        'total': len(MOVIE_DATASET)
    })

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'success': True,
        'status': 'healthy',
        'message': 'Movie Recommendation RL API is running'
    })

if __name__ == '__main__':
    print("=" * 60)
    print("Movie Recommendation System with Reinforcement Learning")
    print("=" * 60)
    print("\nRL Algorithms Used:")
    print("1. Thompson Sampling (Multi-Armed Bandit)")
    print("2. Contextual Bandit (Linear UCB)")
    print("\nAPI Endpoints:")
    print("- POST /api/recommend - Get recommendations")
    print("- POST /api/feedback - Record user feedback")
    print("- GET  /api/stats - Get RL model statistics")
    print("- GET  /api/movies - Get all movies")
    print("- GET  /api/health - Health check")
    print("\nStarting server on http://localhost:5000")
    print("=" * 60)
    
    app.run(debug=True, port=5000)