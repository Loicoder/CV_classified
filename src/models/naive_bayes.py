"""
    Cài đặt thuật toán Bayes ngây thơ từ đầu.
"""
import numpy as np

class NaiveBayes():
    def __init__(self, alpha: float = 1e-05, base_variance: float = 0.0001):
        self.name = "NaiveBayes"
        self.alpha = alpha
        self.base_variance = base_variance

    def get_params(self):
        return {
            "alpha": self.alpha,
            "base_variance": self.base_variance
        }

    def get_history(self):
        return None
    
    def fit(self, X, y):
        n_samples, n_features = X.shape
        self._classes = np.unique(y)
        n_classes = len(self._classes)
        self.n_numeric_features = 8
        self.n_boolean_features = n_features - self.n_numeric_features

        # tính toán trung bình, độ lệch chuẩn và xác suất tiên nghiệm cho mỗi nhãn
        self._mean = np.zeros((n_classes, self.n_numeric_features), dtype=np.float64)
        self._variance = np.zeros((n_classes, self.n_numeric_features), dtype=np.float64)
        self._prior = np.zeros(n_classes, dtype=np.float64)
        self._boolean_prob = np.zeros((n_classes, self.n_boolean_features))

        for index, clss in enumerate(self._classes):
            X_class = X[ y==clss ]

            X_class_numeric = X_class[:, :self.n_numeric_features]
            X_class_boolean = X_class[:, self.n_numeric_features:]

            self._mean[index, :] = self._cal_mean(X_class_numeric)
            self._variance[index, :] = self._cal_var(X_class_numeric, index)
            self._prior[index] = X_class.shape[0] / float(n_samples)
            self._boolean_prob[index, :] = self._cal_boolean_prob(X_class_boolean)

        return self

    def _cal_mean(self, X_class):
        return np.mean(X_class, axis=0)

    def _cal_var(self, X_class_numeric, class_index):
        variance = np.var(X_class_numeric, axis=0, ddof=1)
        return np.maximum(variance, self.base_variance)

    def _cal_boolean_prob(self, X_class_boolean):
        n_class = X_class_boolean.shape[0]
        n_ones = np.sum(X_class_boolean, axis=0)

        return (n_ones + self.alpha) / (n_class + 2 * self.alpha)

    # pdf - probability density function
    def _cal_pdf(self, x, class_index):
        mean = self._mean[class_index]
        variance = self._variance[class_index]

        return -0.5 * (
            np.log(2 * np.pi * variance)
            + ((x - mean) ** 2) / variance
        )

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)

        numeric = X[:, :self.n_numeric_features]
        boolean = X[:, self.n_numeric_features:]

        log_prior = np.log(self._prior)

        diff = numeric[:, None, :] - self._mean[None, :, :]

        log_gaussian = -0.5 * (
            np.log(2 * np.pi * self._variance[None, :, :])
            + (diff ** 2) / self._variance[None, :, :]
        )

        numeric_posterior = np.sum(log_gaussian, axis=2)

        log_prob = np.log(self._boolean_prob)
        log_not_prob = np.log1p(-self._boolean_prob)

        boolean_posterior = (
            boolean @ log_prob.T
            + (1 - boolean) @ log_not_prob.T
        )

        posterior = (
            log_prior[None, :]
            + numeric_posterior
            + boolean_posterior
        )

        best_indices = np.argmax(posterior, axis=1)
        return self._classes[best_indices]

