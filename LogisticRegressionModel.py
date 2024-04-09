import numpy as np


class LogisticRegressionModel:
    def __init__(self, learning_rate=0.01, lambda_val=0.1, epsilon=1e-4):
        self.learning_rate = learning_rate
        self.lambda_val = lambda_val
        self.epsilon = epsilon
        self.weights = None
        self.bias = None

    def softmax(self, Z):

        # Calculating exponential for nine classes
        exponential_Z = np.exp(Z[:, : -1])
        # Normalizing
        norm_exp = 1 + np.sum(exponential_Z, axis=1, keepdims=True)
        # Calculating probabilities for 9 classes
        probabilities = exponential_Z / norm_exp
        # Calculating the probability for the last class
        last_class_prob = 1 / norm_exp
        # Concatenating the probabilities for all classes
        total_probabilities = np.hstack((probabilities, last_class_prob))
        return total_probabilities

    # Initializing weight randomly and added bias of zero to last row
    def initialize_weights(self, n_features, n_classes):
        self.weights = np.random.rand(n_features + 1, n_classes) * 0.01  # Bias included
        self.weights[-1, :] = 0
        return self.weights

    # Add's bias to the model at the designated point in the matrix
    def add_bias(self, X):
        return np.hstack((np.ones((X.shape[0], 1)), X))  # Add bias term

    # The train function implements the gradient descent and uses it as a benchmark for improvement.
    def train(self, X, y):
        n_samples, n_features = X.shape
        n_classes = y.shape[1]
        self.initialize_weights(n_features, n_classes)

        prev_loss = float('inf')
        iteration = 0
        while True:  # Loop indefinitely until convergence criteria are met
            self.update_weights(X, y)
            current_loss = self.compute_loss(X, y)

            if abs(prev_loss - current_loss) < self.epsilon:
                print(f'Convergence reached at iteration {iteration}.')
                break

            prev_loss = current_loss
            iteration += 1
            if iteration % 10 == 0:
                print(f'Iteration {iteration}, Loss: {current_loss}')

    """
    The update_weights function is the actual gradient ascent
    """

    def update_weights(self, X, y):
        X_bias = self.add_bias(X)
        predictions = self.predicted_probabilities(X)

        errors = predictions - y
        gradients = np.dot(X_bias.T, errors) / X.shape[0]
        gradients[1:] += (self.lambda_val * self.weights[1:]) / X.shape[0]  # Regularize weights, excluding bias

        self.weights -= self.learning_rate * gradients

    # Calling softmax function to calculate predicted probabilities
    def predicted_probabilities(self, X):
        X_bias = self.add_bias(X)
        Z = np.dot(X_bias, self.weights)
        return self.softmax(Z)

    # Computing the loss for given feature and labels incorporating regularization
    def compute_loss(self, X, y):
        n_samples = X.shape[0]
        predictions = self.predicted_probabilities(X)
        log_likelihood = -np.log(predictions[np.arange(n_samples), y.argmax(axis=1)])
        loss = np.sum(log_likelihood) / n_samples
        regularization = (self.lambda_val / (2 * n_samples)) * np.sum(np.square(self.weights[1:]))  # Exclude bias
        return loss + regularization

    # Predicting class labels for given features
    def predict(self, X):
        probabilities = self.predicted_probabilities(X)
        return np.argmax(probabilities, axis=1)
