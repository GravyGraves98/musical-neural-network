import librosa
import os
import numpy as np
import pandas as pd
from Feat_Extractor import FeatureExtractor  # Assuming this is correctly implemented
from sklearn.preprocessing import LabelEncoder
import concurrent.futures

class LoadAudio:
    def __init__(self, sample_rate=22050, format='.au', feature_extractor=None,
                 output_train_filename="all_features.csv", output_test_filename="test_features.csv", mode="training"):
        self.sample_rate = sample_rate
        self.format = format
        self.feature_extractor = feature_extractor if feature_extractor is not None else FeatureExtractor(sample_rate=sample_rate)
        self.output_train_filename = output_train_filename
        self.output_test_filename = output_test_filename
        self.mode = mode
        self.all_features = []
        self.all_labels = []  # For training, it's genres; for testing, it's filenames
        self.filenames = []  # Specifically for keeping track of filenames in testing mode

    def load_file(self, path):
        try:
            audio, sr = librosa.load(path, sr=self.sample_rate)
            return audio, sr
        except Exception as e:
            print(f"Error loading {path}: {e}")
            return None, None

    def load_and_process_dir(self, dir_path, label=None):
        print(f"Loading from {dir_path}")  # Diagnostic print

        entries = [entry for entry in os.listdir(dir_path) if entry.endswith(self.format)]
        # Sort by number extracted from filename format 'test.[number].au'
        entries.sort(key=lambda x: int(x.split('.')[1]))

        for entry in entries:
            entry_path = os.path.join(dir_path, entry)
            if os.path.isfile(entry_path) and entry.endswith(self.format):
                audio, sr = self.load_file(entry_path)
                if audio is not None:
                    features = self.feature_extractor.extract_features(audio)
                    self.all_features.append(features)
                    if self.mode == "testing":
                        self.all_labels.append(entry.split('.')[1])  # Assuming format is test.[number].au
                        self.filenames.append(entry)
                    else:
                        self.all_labels.append(label)

    def process_directory(self, base_dir):
        if self.mode == "testing":
            self.load_and_process_dir(base_dir)
        else:
            print("Error: process_directory is meant to be used in testing mode.")

    def process_genres(self, genres, base_dir='data/train'):
        if self.mode == "training":
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                futures = [executor.submit(self.load_and_process_dir, os.path.join(base_dir, genre), genre) for genre in genres]

                for future in concurrent.futures.as_completed(futures):
                    try:
                        future.result()
                    except Exception as exc:
                        print(f"Generated an exception: {exc}")
        else:
            print("Error: process_genres is meant to be used in training mode.")

    def save_features(self):
        df_features = pd.DataFrame(self.all_features)

        if self.mode == "testing":
            df_features['filename'] = self.filenames  # Additional column for filenames in testing mode
            output_filename = self.output_test_filename
        else:
            df_features['label'] = self.all_labels  # 'label' will be genres in training mode, and file identifiers in testing mode
            output_filename = self.output_train_filename

        df_features.to_csv(output_filename, index=False)


    # def save_predictons(self, predictions):
    #     file_num = [int(self.filenames.split('.')[1]) for filename in self.filenames]
    #
    #     # Pair each predicition with its file number
    #     pair = list(zip(file_num, self.filenames, predictions))
    #
    #     # Sort file number
    #     pair_sort = sorted(pair, key=lambda x: x[0])
    #
    #     df_predicitons = pd.DataFrame(pair_sort, columns=['File Number', 'Filename', 'Prediction'])
    #
    #     df_predicitons.to_csv(self.output_test_filename)

if __name__ == "__main__":
    # Example usage for training
    feature_extractor = FeatureExtractor(sample_rate=22050)
    loader = LoadAudio(sample_rate=22050, feature_extractor=feature_extractor, mode="training")
    genres = ['blues', 'classical', 'country', 'disco', 'hiphop', 'jazz', 'metal', 'pop', 'reggae', 'rock']
    loader.process_genres(genres)
    loader.save_features()

    # For testing, instantiate a new LoadAudio object with mode="testing"
    # and call loader.process_directory('data/test'), followed by loader.save_features()
    load_test = LoadAudio(sample_rate=22050, feature_extractor=feature_extractor, mode="testing")
    load_test.process_directory('data/test')
    load_test.save_features()