import librosa
import os

class LoadAudio:
    def __init__(self, d_sample_rate=22050, format='.au', preprocess=None):
        self.d_sample_rate = d_sample_rate
        self.format = format
        self.preprocess = preprocess #if preprocess is not None else []

    def load_file(self, path, sr=None):
        if sr is None:
            sr = self.d_sample_rate
        try:
            audio, sr = librosa.load(path, sr=sr)
            for preprocess_fn in self.preprocess:
                audio = preprocess_fn(audio, sr)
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

def normalize(audio, sr):
    audio_mean = audio.mean()
    audio_std = audio.std()
    return (audio - audio_mean) / audio_std

if __name__ == "__main__":
    loader = LoadAudio(preprocess=[normalize])
    filepath = 'data/train/blues/blues.00000.au'
    audio, sr = loader.load_file(filepath)
    print(f"Loaded audio file '{filepath}' with sample rate {sr}")

    print("\nPart 2")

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
        #print(f"Loaded {len(files_data)} Test '{genre_path}'")
