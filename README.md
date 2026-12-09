# Music Genre Recommendation System
Can we develop an algorithm that can accurately recommend the best genres for a user using extracted track elements and song structure?

Dataset: Spotify Tracks Dataset from Kaggle
(https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)

## File Explanations
- `cleaning.ipynb`: removes missing row, checks distribution, and creates sampled dataset **data_split.csv**
  - **data_split.csv**: data created using stratified sampling to include 150 instances of each genre
- `user_data.ipynb`: creates **track_genres.csv**, **unique_tracks.csv**, **user_data.csv**, and **user_interactions.csv**
  - **track_genres.csv**: maps all tracks with any and all genres they may be listed with
  - **unique_tracks.csv**: maps only 1 unique 'track_id' per song
  - **user_data.csv**: simulates user preferences for 1,000 users
  - **user_interactions**: simulates 150 user interactions with tracks and genres
- `lr_baseline.ipynb`: runs the logistic regression baseline model
- `audio_feature_xgboost.ipynb`: runs the XGBoost model
- `content_based_knn.ipynb`: runs the content-based filtering KNN model
- `user_based_knn.ipynb`: runs the collaborative filtering KNN model
- `hybrid_knn.ipynb`: runs the hybrid KNN model
- `svd.ipynb`: runs the SVD model
