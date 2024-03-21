"""
Purpose: Implement logistic regression from scratch.
Methods: Overridden train, predict, and evaluate methods tailored to logistic regression,
plus any additional methods specific to logistic regression, like compute_cost and gradient_descent.
"""

class Logistic_Regression:

    def __init__(self, learning_rate=0.05, error=0.05, lambda_val=0.01):
        self.learning_rate = learning_rate
        self.error = error
        self.lambda_val = lambda_val    # Penalization/Regularization
        self.weights = None
