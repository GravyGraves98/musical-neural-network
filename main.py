"""
This will be the main class where all the code is run, it is a bit of a mess, so
we need to comment to keep track
"""
import pandas as pd
import time
import numpy as np
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.model_selection import train_test_split
from LogisticRegressionModel import LogisticRegressionModel
from sklearn.metrics import accuracy_score
from sklearn import metrics
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC  # Support Vector Machine
from sklearn.ensemble import RandomForestClassifier  # Random Forest
from sklearn.naive_bayes import GaussianNB  # Gaussian Naive Bayes


def eval_models(y_test, pred):

    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt="d")
    n_acc = np.trace(cm) / np.sum(cm)
    print(f"Accuracy calculated from the confusion matrix: {n_acc:.4f}")

    f1_macro_t = f1_score(y_test, pred, average='macro')
    print(f"F1 Score (Macro): {f1_macro_t}")

    f1_micro_t = f1_score(y_test, pred, average='micro')
    print(f"F1 Score (Micro): {f1_micro_t}")

    f1_weighted_t = f1_score(y_test, pred, average='weighted')
    print(f"F1 Score (Weighted): {f1_weighted_t}\n")
    print("--------------------------------------------------------\n")


def main():
    action_type = "test"

    #config = read_config('/home/gravy/Desktop/Machine_Learning/project2/music_logistic_regression/config/config1.yaml')
    data = pd.read_csv('/home/gravy/Desktop/Machine_Learning/project2/music_logistic_regression/all_features.csv')
    data_test = pd.read_csv('/home/gravy/Desktop/Machine_Learning/project2/music_logistic_regression/test_features.csv')


    X = data.iloc[:, :-1].values  # all columns except the last one
    y_labels = data.iloc[:, -1]  # last column contains the labels

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_labels)

    encoder = OneHotEncoder(sparse_output=False)
    y_one_hot = encoder.fit_transform(y_labels.to_numpy().reshape(-1, 1))

    X_train, X_validate, y_train_one_hot, y_test_one_hot, y_train_encoded, y_test_encoded \
        = train_test_split(X, y_one_hot, y_encoded, test_size=0.2, random_state=42)

    print("y_train_one_hot shape:", y_train_one_hot.shape)  # Should be (number_of_train_samples, number_of_classes)
    print("y_test_one_hot shape:", y_test_one_hot.shape)  # Should be (number_of_test_samples, number_of_classes)

    """
    Here is where we standardize our data, it has to be after the test/train split,
    just a fancy way of normalizing everything.
    """
    scaler = StandardScaler()
    #
    # # Fit on training set only
    # scaler.fit(X_train)
    #
    # # Apply transform to both the training set and the test set
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_validate)


    """
    Here is where I will call the Principal Component Analysis (PCA)
    """
    # Get variance and ratio of all featues
    pca = PCA()
    pca.fit(X_train_scaled)
    exp_variance = pca.explained_variance_ratio_

    # plot the variance
    fig, ax = plt.subplots()
    ax.bar(range(pca.n_components_), exp_variance)
    ax.set_xlabel('Principal Component #')
    ax.set_ylabel('Explained variance ratio')

    # plt.show()

    # Calculating the cumulative explained variance
    cum_exp_var = np.cumsum(exp_variance)

    fig, ax = plt.subplots()
    ax.plot(cum_exp_var)
    ax.axhline(y=0.85, linestyle='--')

    # plt.show()

    pca = PCA(n_components=25)

    train_pca = pca.fit_transform(X_train_scaled)
    test_pca = pca.transform(X_test_scaled)

    #LR = LogisticRegressionModel(learning_rate=0.001, n_iterations=100000, lambda_val=0.01, tolerance=1e-5)
    LR = LogisticRegressionModel(learning_rate=0.01, lambda_val=0.01, epsilon=1e-5)
    Tree = DecisionTreeClassifier(random_state=42)
    SVM = SVC(probability=True, random_state=42)  # For SVM
    RF = RandomForestClassifier(random_state=42)  # For Random Forest
    GNB = GaussianNB()  # For Gaussian Naive Bayes


    # Training Classifier
    LR.train(train_pca, y_train_one_hot)
    Tree.fit(train_pca, y_train_one_hot)
    SVM.fit(train_pca, y_train_encoded)
    RF.fit(train_pca, y_train_one_hot)
    GNB.fit(train_pca, y_train_encoded)

    # Making Predicitons
    y_pred = LR.predict(test_pca)
    pred_labels_tree = Tree.predict(test_pca)
    pred_labels_rf = RF.predict(test_pca)
    pred_labels_gnb = GNB.predict(test_pca)
    pred_labels_svm = SVM.predict(test_pca)
    # print(y_pred.shape)

    #  Assuming y_test is one-hot encoded and y_pred is not
    y_test_multiclass = np.argmax(y_test_one_hot, axis=1)
    pred_labels_tree_mult = np.argmax(pred_labels_tree, axis=1)
    pred_labels_rf_mult = np.argmax(pred_labels_rf, axis=1)
    #pred_labels_gnb_mult = np.argmax(pred_labels_gnb, axis=1)

    accuracy = accuracy_score(y_test_multiclass, y_pred)
    print(f"Accuracy: {accuracy}")
    # print(y_train.shape)
    # print(X.shape)

    cm = confusion_matrix(y_test_multiclass, y_pred)
    sns.heatmap(cm, annot=True, fmt="d")
    n_acc = np.trace(cm) / np.sum(cm)
    print(f"Accuracy calculated from the confusion matrix: {n_acc:.4f}")
    # plt.xlabel('Predicted')
    # plt.ylabel('True')
    # plt.show()

    print("--------------------------------------------------------\n")
    print("\nLogistic Regression\n")
    eval_models(y_test_multiclass, y_pred)

    print("Decison Tree\n")
    eval_models(y_test_multiclass, pred_labels_tree_mult)

    print("Random Forest\n")
    eval_models(y_test_multiclass, pred_labels_rf_mult)

    print("Gaussian Naive Bayes\n")
    eval_models(y_test_encoded, pred_labels_gnb)

    print("Support Vector Machines (SVM)\n")
    eval_models(y_test_encoded, pred_labels_svm)




    if action_type == "test":
        # Preprocess the test set
        X_test = data_test.iloc[:, :-1].values  # Assuming last two columns are 'label' and 'filename'
        filenames = data_test['filename'].values
        X_test_scaled = scaler.transform(X_test)
        X_test_pca = pca.transform(X_test_scaled)

        genres = ['blues', 'classical', 'country', 'disco', 'hiphop', 'jazz', 'metal', 'pop', 'reggae', 'rock']

        # Predict on the test set
        y_pred_test = LR.predict(X_test_pca)

        #class_labels = encoder.categories[0] # Get original class labels
        #predicted_labels = class_labels[y_pred_test]
        predicted_labels = [genres[index] for index in y_pred_test]

        # Inverse transform of one-hot encoding
        #predicted_labels = encoder.inverse_transform(y_pred_test.reshape(-1, 1))

        # Save predictions to CSV
        predictions_df = pd.DataFrame({
            'id': filenames,
            'class': predicted_labels
        })
        predictions_df.to_csv('predictions.csv', index=False)
        print("Predictions saved to predictions.csv")


if __name__ == "__main__":
    start_time = time.time()
    main()
    time_elapsed = time.time() - start_time
    print("Runtime (secs): ", time_elapsed)
