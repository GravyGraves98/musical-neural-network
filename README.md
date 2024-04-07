This is the second machine learning project that implements Logistic Regression
and Gradient Descent.

This Program:

- How to run the code will go here:
- Make sure you are running python 3.10, we were not able to get libraries to properly work
  with newer versions of python.
- In order to run the program properly from beginning to end, you must first run the LoadAudio class.
  This class will load all the audio, and it calls the Feat_Extractor Class which loads all the features
  for both training and testing. These features will be saved within their own csv files, one for training
  and the other for the official test submission.
- There is a good change you will run into this warning:

 /usr/lib/python3/dist-packages/scipy/__init__.py:146: UserWarning: A NumPy version >=1.17.3 and <1.25.0 is required for this version of SciPy (detected version 1.26.4
  warnings.warn(f"A NumPy version >={np_minversion} and <{np_maxversion}"

- You should be able to just ignore it, the program will still run.

File Manifest:

* LoadAudio Class - The load audio class takes in each audio file from their given directory
					and loads them so the feature extractor can work.

* Feat_Extractor - Extracts the features from each audio file, currently we are only extracting
    			   MFCC and Chroma.

* LogisticRegressionModel - Where the scratch Logistic Regression machine learning model is formed.
  							Implements gradient ascent and matrix multiplication as a form of improving.

* Main - Where all the code comes together to run. Comparisons to other modes are demonstrated here. Data
  		 visualization is implemented here as well.

* config1.yaml -

    - action_type: "test" 	# Choose test to run only train and test. Chose all to run train/test/visualization
    - learning_rate: 0.01
    - lambda_val: 0.1
    - epsilon: 1e-6

	These are the tests and hyperparameters that can be edited in this file for different results

* Config_Reader - The class that reads the config1.yaml file


Contributions:

* Jacob - Worked on the load audio class, set up the feature extractor and made sure everything was
		  properly saved into csv files. Worked on half of the report and aspects of Logistic Regression
		  class.

* Manju - Worked on the Logistic Regression Model class and worked on the half of report 

Team Name: The team name will be my name JacobKGraves on Kaggle
Final Kaggle Score: 0.59000, 59%, 04/7/24