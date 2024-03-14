import librosa
import os
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from Feat_Extractor import FeatureExtractor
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


class Feature_Writer:
    def __init__(self, output_dir='feature_output'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def write_feats(self, features, file_name):
        """
        Writes the given features to a file within the output directory.

        :param features: The feature vector to write.
        :param file_name: The base name for the output file.
        """
        output_path = os.path.join(self.output_dir, f"{file_name}.csv")
        np.savetxt(output_path, features.reshape(1, features.size), fmt='%f', delimiter=',')


# def normalize(audio, sr):
#     audio_mean = audio.mean()
#     audio_std = audio.std()
#     return (audio - audio_mean) / audio_std


if __name__ == "__main__":

    # Initialize the feature extractor with the desired sample rate
    feature_extractor = FeatureExtractor(sample_rate=22050)

    # Initialize LoadAudio with the feature extractor
    loader = LoadAudio(d_sample_rate=22050, feature_extractor=feature_extractor)

    writer = Feature_Writer(output_dir='extracted_features')

    # Load a specific file and extract its features
    filepath = 'data/train/blues/blues.00000.au'
    features, sr = loader.load_file(filepath)
    print(f"Loaded and extracted features for '{filepath}' with sample rate {sr}")

    # print("\nPart 2")
    # directory_path = '/home/gravy/Desktop/Machine_Learning/project2/music_logistic_regression/data/train/classical'
    # files_data = loader.load_dir(directory_path)
    # print(f"Loaded {len(files_data)} files from '{directory_path}'")
    #
    # print("\nPart 3")

    genres = ['blues', 'classical', 'country', 'disco', 'hiphop', 'jazz', 'metal', 'pop', 'reggae', 'rock']
    for genre in genres:
        print(f"Loading {genre} files...")
        genre_path = os.path.join('data/train', genre)
        files_data = loader.load_dir(genre_path)
        # print(f"Loaded {len(files_data)} Test '{genre_path}'")

        for audio, sr, filename in files_data:
            features = feature_extractor.extract_features(audio)
            writer.write_feats(features, f"{genre}_{os.path.splitext(filename)[0]}")
