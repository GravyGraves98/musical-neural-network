"""
This will be the main class where all the code is run
"""
import pandas as pd
import time
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from LogisticRegressionModel import LogisticRegressionModel
from sklearn.metrics import accuracy_score
from sklearn import metrics
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

def calc_balanced_accuracy(y_true, y_pred):
    conf_matrix = metrics.confusion_matrix(y_true, y_pred)
    # print(conf_matrix)
    TN = conf_matrix[0, 0]
    FP = conf_matrix[0, 1]
    FN = conf_matrix[1, 0]
    TP = conf_matrix[1, 1]
    # print(TN, FP, FN, TP)
    TPR = TP / (TP + FN)
    TNR = TN / (TN + FP)
    balanced_accuracy = (TPR + TNR) / 2
    return balanced_accuracy



def main():
    #config = read_config('/home/gravy/Desktop/Machine_Learning/project2/music_logistic_regression/config/config1.yaml')
    data = pd.read_csv('/home/gravy/Desktop/Machine_Learning/project2/music_logistic_regression/all_features.csv')

    X = data.iloc[:, :-1].values  # all columns except the last one
    y_labels = data.iloc[:, -1]  # last column contains the labels

    encoder = OneHotEncoder(sparse_output=False)
    y = encoder.fit_transform(y_labels.to_numpy().reshape(-1, 1))

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize the scaler
    scaler = StandardScaler()

    # Fit on training set only
    scaler.fit(X_train)

    # Apply transform to both the training set and the test set
    X_train = scaler.transform(X_train)
    X_test = scaler.transform(X_test)

    LR = LogisticRegressionModel(learning_rate=0.001, n_iterations=100000, lambda_val=0.01, tolerance=1e-4, random_seed=42)

    # Training Classifier
    LR.train(X_train, y_train)

    # Making Predicitons
    y_pred = LR.predict(X_test)

    #  Assuming y_test is one-hot encoded and y_pred is not
    y_test_multiclass = np.argmax(y_test, axis=1)

    accuracy = accuracy_score(y_test_multiclass, y_pred)
    print(f"Accuracy: {accuracy}")
    print(y_train.shape)
    print(X.shape)

    cm = confusion_matrix(y_test_multiclass, y_pred)
    sns.heatmap(cm, annot=True, fmt="d")
    n_acc = np.trace(cm) / np.sum(cm)
    print(f"Accuracy calculated from the confusion matrix: {n_acc:.4f}")
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.show()



if __name__ == "__main__":
    start_time = time.time()
    main()
    time_elapsed = time.time() - start_time
    print("Runtime (secs): ", time_elapsed)