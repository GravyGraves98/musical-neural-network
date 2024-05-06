This is the readme for our Neural Network project 3.


How to run each class:

I am currently running python 3.10.12 and my parter is running 3.12 so the actual version does not matter too
much, just make sure it is relatively recent version.

Another thing to consider is if you have Nvidia GPU's. If so the CNN class will detect those and run them, if not
the program will utilize your CPU's. It will take a bit longer to run though.

Installs you must have before running the code:

pip install pytorch_lightning
pip install torchivz
pip install torchview

Each class is meant to be run individually. There are three classes that this project focuses on.

1. MLP.py - This class handles our Mulit-Layer Perceptron.
2. cnn.ipynb - This class holds the code to Convolution Neural Networks. This class utilizes jypter notebook
   so I recomend using vs code for this portion if it run at all.
3. transfer_learning.py - This class uses a futher outside model for comparison.

The other side classes are all basically just helper functions.

* LoadAudio.py - Properly loads the audio files so they can be extracted.
* Feat_Extractor.py - Extracts the features so the MLP has features to work with.
* load_spectro.py - This class loads the spectrograms for each audio file
* The csv files do and are exactly what each one is titled to do.

References:
The MLP/CNN/Transfer learning code are all code that was slightly modified but given to us by 
Professor Estrada

MLP: https://colab.research.google.com/drive/1fv2YW2NlS0WO672SkylMTge0FhdZKxRC?usp=sharing
CNN: https://www.kaggle.com/code/shadabhussain/cifar-10-cnn-using-pytorch
TL: https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html


Kaggle Submission: Accuracy 57% April 30th

Jacob: Put together MLP, and CNN portion of this project. Implemented code to read audio files and spectrograms. Wrote about the same
       topics on the Report

Manju: Worked on all aspects of the transfer learning class, and worked on other half of the report.