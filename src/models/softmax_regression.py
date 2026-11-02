import numpy as np


class SoftmaxRegression():
    def __init__(self, learning_rate: float = 0.3, iters: int = 1000):
        self.name = "SoftmaxRegression"
        self.lr = learning_rate
        self.iters = iters
        self._classes = None
        self.weights = None
        self.bias = None
        self.loss_history = None

    def get_params(self):
        return {
            "learning_rate": self.lr,
            "iters": self.iters
        }

    def get_history(self):
        return self.loss_history
    
    def fit(self, X, y):
        self.n_samples, self.n_features = X.shape
        self._classes, self.y_idx = np.unique(y, return_inverse=True)
        self.weights = np.zeros((self.n_features, len(self._classes)))
        self.bias = np.zeros(len(self._classes))
        self.loss_history = []

        for i in range(self.iters):
            loss, grad_w, grad_b = self._cal_loss_and_gradient(X, self.y_idx, self.weights, self.bias)
            self.loss_history.append(loss)
            self.weights = self.weights - self.lr * grad_w
            self.bias = self.bias - self.lr * grad_b
        
        return self

    
    def _cal_loss_and_gradient(self, X, y_idx, w, b):
        n_samples = X.shape[0]

        z = X @ w + b

        z_max = np.max(z, axis=1, keepdims=True)
        log_sum_exp = (
            z_max[:, 0]
            + np.log(np.sum(np.exp(z - z_max), axis=1))
        )

        correct_class_scores = z[np.arange(n_samples), y_idx]
        loss = np.mean(log_sum_exp - correct_class_scores)

        grad = self._softmax_function(z)
        grad[np.arange(n_samples), y_idx] -= 1
        grad /= n_samples

        grad_w = X.T @ grad
        grad_b = np.sum(grad, axis=0)

        return loss, grad_w, grad_b


    def _softmax_function(self, z):
        z = z - np.max(z, axis=1, keepdims=True)
        e = np.exp(z)
        return e / np.sum(e, axis=1, keepdims=True)

    def predict_prob(self, X):
        return self._softmax_function(np.dot(X, self.weights) + self.bias)

    def predict(self, X):
        return self._classes[np.argmax(self.predict_prob(X), axis=1)]
