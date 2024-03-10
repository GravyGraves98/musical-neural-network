This is the second machine learning project that implements Logistic Regression
and Gradient Descent.

Goals:

Feature Extraction:
- Extract features from each audio file (we can choose our own)
	* Short-TIme Fourier Transfrom (STFT)
	* Mel-Frequency Cepstral Coefficients (MFCC)
	* Chroma feature
	* Spectral Contrast
	* Temporal features (zero-crossing rate, energy)
- Choose a suitable frame size and hop size for feature extraction
- Store extracted features along with their corresponding labels (genre) in a datase


Dimensionality Reduction:
- If the feature space is high-dimensional, apply Principal Component Analysis (PCA). 
  Choose the number of components/factors based on explained variance or cross-validation.


ML Models:
- Train LR model on training set. Tune hyperparameters using techniques like grid search or random search
- Additionally, compare and contrast the LR accuracy with other machin learning algorithms like:
	* Random Forest
	* Gaussian Naive Bayes
	* Gradient Boosting Machines
	* Support Vector Machines (SVM)


Evaluations:
- Evaluate the trained model on the testing set using metrics such as accruacy, precision, recall, F1-score.
  Provide confusion matrices as needed
- Cross-validation can also be applied for robust evaluation


Analysis:
- Analyze misclassified samples to understand where the model is struggling.
- Consider re-evaluating feature selection, feature extraction parameters, or trying more advanced
  techniques if performance is not satisfactory.


* This readme will change as we progress through the project
