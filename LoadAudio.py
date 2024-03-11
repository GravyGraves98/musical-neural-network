import librosa
import os

class LoadAudio:
    def __init__(self, sample_rate=22050, format='.au', preprocess=None):
        self.d_sample_rate = sample_rate
        self.format = format
        self.preprocess = preprocess

    def load_file(self, path, sample_rate=None):
        if sample_rate is None:
            sample_rate = self.d_sample_rate

    def load_dir(self, dir_path):
        files_data = []
        for filename in os.listdir(dir_path):
            if filename.endswith('.au'):
                path = os.path.join(dir_path, filename)
                audio, sr = self.load_file(path)
                if audio is not None:
                    files_data.append((audio, sr, filename))
        return files_data

