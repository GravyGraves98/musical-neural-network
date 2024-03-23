"""
Purpose: Implement logistic regression from scratch.
Methods: Overridden train, predict, and evaluate methods tailored to logistic regression,
plus any additional methods specific to logistic regression, like compute_cost and gradient_descent.
"""

import numpy as np


class LogisticRegressionModel:
    def __init__(self, learning_rate, n_iterations, lambda_val, tolerance, random_seed):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.lambda_val = lambda_val  # Regularization parameter
        self.tolerance = tolerance  # Essentially just the error allowed at the top of the gradient descent
        self.random_seed = random_seed

    def softmax(self, z):
        e_z = np.exp(z - np.max(z, axis=1, keepdims=True))  # for numerical stability
        return e_z / np.sum(e_z, axis=1, keepdims=True)

    def compute_gradient(self, X, y, weights):
        predictions = self.softmax(np.dot(X, weights))
        error = predictions - y
        #gradient = np.dot(error.T, X) - self.lambda_val * weights
        gradient = np.dot(X.T, error) / X.shape[0] - self.lambda_val * weights
        return gradient

    def train(self, X, y):
        if self.random_seed is not None:
            np.random.seed(self.random_seed)  # Set the random seed if specified

        n_samples, n_features = X.shape
        n_classes = y.shape[1]
        self.weights = np.random.randn(n_features, n_classes)

        # Convert y to one-hot encoding
        y_one_hot = y

        for i in range(self.n_iterations):
            gradient = self.compute_gradient(X, y_one_hot, self.weights)
            prev_weight = self.weights.copy()
            self.weights += self.learning_rate * gradient

            weight_change = np.linalg.norm(self.weights - prev_weight)
            if weight_change < self.tolerance:
                print(f"Convergence obtained at {i}th iteration")
                break

    def predict_prob(self, X):
        return self.softmax(np.dot(X, self.weights))

    def predict(self, X):
        probabilities = self.predict_prob(X)
        return np.argmax(probabilities, axis=1)
