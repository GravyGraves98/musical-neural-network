import os
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt

class SpectrogramGenerator:
    def __init__(self, sample_rate=22050, audio_format='.au', train_dir='data/train', spec_dir='data/spec_train'):
        self.sample_rate = sample_rate
        self.audio_format = audio_format
        self.train_dir = train_dir
        self.spec_dir = spec_dir

    def create_spectrogram(self, audio_file_path):
        # Load the audio file
        audio, sr = librosa.load(audio_file_path, sr=self.sample_rate)
        # Create a spectrogram
        S = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=128, fmax=8000)
        S_dB = librosa.power_to_db(S, ref=np.max)
        return S_dB

    def save_spectrogram(self, S_dB, output_file_path):
        plt.figure(figsize=(10, 4))
        librosa.display.specshow(S_dB, sr=self.sample_rate, x_axis='time', y_axis='mel', fmax=8000)
        plt.subplots_adjust(left=0,right=1,top=1,bottom=0)
        #plt.colorbar(format='%+2.0f dB')
        #plt.title('Mel Spectrogram')
        plt.axis('off')
        #plt.tight_layout()
        plt.savefig(output_file_path, bbox_inches='tight', pad_inches=0)
        plt.close()

    def process_genre(self, genre):
        # Paths for the audio files and spectrogram output
        genre_dir = os.path.join(self.train_dir, genre)
        spec_genre_dir = os.path.join(self.spec_dir, genre)
        os.makedirs(spec_genre_dir, exist_ok=True)

        # Process each file in the genre directory
        for audio_file in os.listdir(genre_dir):
            if audio_file.endswith(self.audio_format):
                audio_file_path = os.path.join(genre_dir, audio_file)
                spectrogram = self.create_spectrogram(audio_file_path)

                # Output filename for the spectrogram
                spec_file_name = audio_file.replace(self.audio_format, '.png')
                spec_file_path = os.path.join(spec_genre_dir, spec_file_name)

                self.save_spectrogram(spectrogram, spec_file_path)
                print(f'Saved spectrogram for {audio_file} in {spec_genre_dir}/')

    def process_test_data(self, test_dir='data/test', spec_test_dir='data/spec_test'):
        os.makedirs(spec_test_dir, exist_ok=True)

        # Process each file in the test directory
        for audio_file in os.listdir(test_dir):
            if audio_file.endswith(self.audio_format):
                audio_file_path = os.path.join(test_dir, audio_file)
                spectrogram = self.create_spectrogram(audio_file_path)

                # Output filename for the spectrogram
                spec_file_name = audio_file.replace(self.audio_format, '.png')
                spec_file_path = os.path.join(spec_test_dir, spec_file_name)

                self.save_spectrogram(spectrogram, spec_file_path)
                print(f'Saved spectrogram for {audio_file} in {spec_test_dir}/')

    def process_all_genres(self):
        # Get the list of genres from the train directory
        genres = [d for d in os.listdir(self.train_dir) if os.path.isdir(os.path.join(self.train_dir, d))]

        # Process each genre
        for genre in genres:
            self.process_genre(genre)
            print(f'Finished processing genre: {genre}')

if __name__ == "__main__":
    spec_generator = SpectrogramGenerator()
    spec_generator.process_all_genres()

    #spec_generator.process_test_data(test_dir='data/test', spec_test_dir='data/spec_test')
