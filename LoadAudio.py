import librosa
import os
import numpy as np
import csv

import pandas as pd
from Feat_Extractor import FeatureExtractor
from sklearn.preprocessing import StandardScaler
import concurrent.futures
"""
What this python file is doing is loading all the audio files
Then it is extracting the features.
Then it is writing those extracted features to their own files in the
directory extracted_features.

We will then do proper test/train split on the extracted_features
directory with logistic regression and other models.
"""
class LoadAudio:
    def __init__(self, d_sample_rate=22050, format='.au', preprocess=None, feature_extractor=None):
        self.d_sample_rate = d_sample_rate
        self.format = format
        self.preprocess = preprocess if preprocess is not None else []
        self.feature_extractor = feature_extractor

    def load_file(self, path, sr=None):
        if sr is None:
            sr = self.d_sample_rate
        try:
            audio, sr = librosa.load(path, sr=sr)
            if self.feature_extractor is not None:
                features = self.feature_extractor.extract_features(audio)
                for func in self.preprocess:
                    features = func(features, sr)
                return audio, sr
        except Exception as e:
            print(f"Error loading {path}: {e}")
            return None, None

    def load_dir(self, dir_path, sr=None):
        if sr is None:
            sr = self.d_sample_rate
        files_data = []
        print(f"Loading from {dir_path}")  # Diagnostic print
        print(f"Current working directory: {os.getcwd()}")  # Diagnostic print

        for entry in os.listdir(dir_path):
            entry_path = os.path.join(dir_path, entry)
            if os.path.isfile(entry_path) and entry.endswith('.au'):
                print(f"Attempting to load {entry_path}")  # Diagnostic print
                result = self.load_file(entry_path, sr)
                if result is not None:
                    audio, sr_loaded = result
                    files_data.append((audio, sr_loaded, entry))
                else:
                    print(f"Failed to load {entry_path}")  # Diagnostic print

        print(f"Loaded {len(files_data)} files from '{dir_path}'")  # Diagnostic print
        return files_data



# class Feature_Writer:
#     def __init__(self, output_dir='feature_output'):
#         self.output_dir = output_dir
#         os.makedirs(output_dir, exist_ok=True)
#
#     def write_feats(self, features, file_name):
#         """
#         Writes the given features to a file within the output directory.
#
#         :param features: The feature vector to write.
#         :param file_name: The base name for the output file.
#         """
#         output_path = os.path.join(self.output_dir, f"{file_name}.csv")
#         np.savetxt(output_path, features.reshape(1, features.size), fmt='%f', delimiter=',')

"""
Treat everything below this as if it were in main
"""
if __name__ == "__main__":

    # Initialize the feature extractor with the desired sample rate
    feature_extractor = FeatureExtractor(sample_rate=22050)

    # Initialize LoadAudio with the feature extractor
    loader = LoadAudio(d_sample_rate=22050, feature_extractor=feature_extractor)

    genres = ['blues', 'classical', 'country', 'disco', 'hiphop', 'jazz', 'metal', 'pop', 'reggae', 'rock']

    all_features = []


def process_genre(genre):

    print(f"Loading {genre} files...")
    genre_path = os.path.join('data/train', genre)
    files_data = loader.load_dir(genre_path)

    for audio, sr, filename in files_data:
        features = feature_extractor.extract_features(audio)
        # Add a dictionary for each file's features, including its metadata

        all_features.append(features)


# Process each genre
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
    futures = [executor.submit(process_genre, genre) for genre in genres]

    for future in concurrent.futures.as_completed(futures):
        try:
            future.result()
        except Exception as exc:
            print(f"Generated an exception: {exc}")

df_features = pd.DataFrame(all_features)
scaler = StandardScaler()
standard_feats = scaler.fit_transform(df_features)
df_standard = pd.DataFrame(standard_feats, columns=df_features.columns)


# Write the features to a single file
output_filename = "all_features.csv"
df_standard.to_csv(output_filename, index=False)
df_standard = np.loadtxt(output_filename, delimiter=',', skiprows=1)

