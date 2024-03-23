"""
Purpose: Extract features from audio signals.
Methods: extract_stft, extract_mfcc, extract_chroma, extract_spectral_contrast, extract_temporal_features.
Each method corresponds to a different feature extraction technique.
You could also have a method like extract_all_features that combines all individual feature extraction methods into one comprehensive feature set.
"""

import librosa
import numpy as np
"""
This class purely extracts the features.
Right now we are only extracted mfcc and chroma
"""

class FeatureExtractor:
    def __init__(self, sample_rate=22050):
        self.sample_rate = sample_rate

    def extract_features(self, audio):
        # Wrapper method to extract all features
        features = np.hstack([
            self.extract_mfcc(audio),
            self.extract_chroma(audio),
        ])
        return features

    def extract_mfcc(self, audio):
        mfcc = librosa.feature.mfcc(y=audio, sr=self.sample_rate, n_fft=4096, hop_length=512, n_mfcc=20)
        # Further processing like mean, delta could be applied here
        return np.mean(mfcc, axis=1)

    def extract_chroma(self, audio):
        chroma = librosa.feature.chroma_stft(y=audio, sr=self.sample_rate, n_fft=4096, hop_length=512, n_chroma=20)
        return np.mean(chroma, axis=1)

    def extract_features(self, audio):
        # Combine MFCC and Chroma features
        mfcc_features = self.extract_mfcc(audio)
        chroma_features = self.extract_chroma(audio)
        return np.hstack((mfcc_features, chroma_features))
        #return np.hstack((mfcc_features))