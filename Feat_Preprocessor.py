"""
Purpose: Preprocess features for model input.
Methods: normalize_features, standardize_features, reduce_dimensionality (applies PCA).
"""
import librosa
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

"""
Right now this class is not being used, maybe we should use this before
extracting the features or maybe after.
"""


class Preprocessor:
    def __init__(self):
        self.pca = PCA(n_components=0.95)
        self.scalar = StandardScaler()

    def normalize(self, audio, sr):
        return librosa.util.normalize(audio)

    def standardize_features(self, audio, sr):
        # Assuming audio is already converted to a feature matrix
        # You need to fit the scaler only during training, then transform during both training and testing
        # This example directly applies transform, adjust according to your logic
        audio_scaled = self.scalar.fit_transform(audio.reshape(-1, 1)).flatten()
        #return self.scalar.fit_transform(audio)
        return audio_scaled

    def reduce_dimensionality(self, audio, sr):
        # Assuming audio is already converted to a feature matrix
        return self.pca.fit_transform(audio)


#preprocessor = Preprocessor()
# load_audio = LoadAudio(preprocess=[preprocessor.normalize_features, preprocessor.standardize_features, preprocessor.reduce_dimensionality])