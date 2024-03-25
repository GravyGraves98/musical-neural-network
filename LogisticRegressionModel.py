import numpy as np

class LogisticRegressionModel:
    def __init__(self, learning_rate=0.01, n_iterations=1000, lambda_val=0.1, tolerance=1e-4):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.lambda_val = lambda_val  # Regularization parameter
        self.tolerance = tolerance  # Convergence criterion
        self.weights = None
        self.bias = None

    def _initialize_parameters(self, n_features, n_classes):
        self.weights = np.random.randn(n_features, n_classes) * 0.01
        self.bias = np.zeros(n_classes)

    def _softmax(self, z):
        e_z = np.exp(z - np.max(z, axis=1, keepdims=True))  # for numerical stability
        return e_z / np.sum(e_z, axis=1, keepdims=True)

    def _compute_cost(self, y_one_hot, predictions):
        # print("predictions shape:", predictions.shape)
        # print("y_one_hot shape inside _compute_cost:", y_one_hot.shape)
        n_samples = y_one_hot.shape[0]
        #cost = -np.mean(np.sum(y_one_hot * np.log(predictions), axis=1))
        cost = -np.mean(np.sum(y_one_hot * np.log(predictions + 1e-15), axis=1))  # Added epsilon to avoid log(0)
        reg_term = (self.lambda_val / (2 * n_samples)) * np.sum(np.square(self.weights))
        return cost + reg_term

    def train(self, X, y_one_hot):
        n_samples, n_features = X.shape
        n_classes = y_one_hot.shape[1]  # Assuming y has classes labeled as 0...K-1
        self._initialize_parameters(n_features, n_classes)


        prev_cost = float('inf')  # Initialize previous cost as infinity

        for i in range(self.n_iterations):
            model = np.dot(X, self.weights) + self.bias
            predictions = self._softmax(model)
            #print("Shapes before computing cost:", y_one_hot.shape, predictions.shape)
            errors = y_one_hot - predictions
            dw = np.dot(X.T, errors) / n_samples
            db = np.sum(errors, axis=0) / n_samples
            self.weights += self.learning_rate * (dw - self.lambda_val * self.weights)
            self.bias += self.learning_rate * db

            if i % 100 == 0 or i == self.n_iterations - 1:
                cost = self._compute_cost(y_one_hot, predictions)
                print(f"Cost after iteration {i}: {cost}")

                if abs(prev_cost - cost) < self.tolerance:
                    print(f"Convergence reached at iteration {i}.")
                    break

                prev_cost = cost


    def predict(self, X):
        model = np.dot(X, self.weights) + self.bias
        predictions = self._softmax(model)
        return np.argmax(predictions, axis=1)


