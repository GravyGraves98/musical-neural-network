This is the second machine learning project that implements Logistic Regression
and Gradient Descent.

This Program:

- How to run the code will go here:
- Make sure you are running python 3.10, we were not able to get libraries to properly work
  with newer versions of python.
- In order to run the program properly from begining to end, you must first run the LoadAudio class.
  This class will load all the audio and it calls the Feat_Extractor Class which loads all the features
  for both training and testing. These features will be saved within their own csv files, one for training
  and the other for the official test submission.

File Manifest:

* LoadAudio Class - The load audio class takes in each audio file from their given directory
					and loads them so the feature extractor can work.

* Feat_Extractor - Extracts the features from each audio file, currently we are only extracting
    			   MFCC and Chroma.

* LogisticRegressionModel - Where the scratch Logistic Regression machine learning model is formed.
  							Implements gradient ascent and matrix multiplication as a form of improving.

* Main - Where all the code comes together to run. Comparisons to other modes are deomstrated here. Data
  		 visualization is implemented here as well.


Contributions:

* Jacob - Worked on the load audio class, set up the feature extractor and made sure everything was
		  properly saved into csv files. Worked on half of the report and aspects of Logistic Regression
		  class.

* Manju -