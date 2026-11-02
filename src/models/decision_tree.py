import numpy as np

class Node():
    def __init__(self, feature=None, threshold=None, left=None, right=None, *, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

    def is_leaf_node(self):
        return self.value is not None

class DecisionTree():
    def __init__(self, min_sample_split=50, max_depth=15):
        self.name = "DecisionTree"
        self.min_sample_split = min_sample_split
        self.max_depth = max_depth
        self.root = None

    def get_params(self):
        return {
            "min_sample_split": self.min_sample_split,
            "max_depth": self.max_depth
        }
    
    def fit(self, X, y):
        self.n_features = X.shape[1]
        self.root = self._grow_tree(X, y)

    def _grow_tree(self, X, y, depth=0):
        n_samples, n_features = X.shape
        n_labels = len(np.unique(y))

        if (depth >= self.max_depth or \
            n_labels == 1 or \
            n_samples<self.min_sample_split):
                leaf_value = self._most_common_label(y)
                return Node(value=leaf_value)

        feat_idxs = np.arange(n_features)
        
        best_feature, best_threshold = self._best_split(X, y, feat_idxs)

        if best_feature is None:
            leaf_value = self._most_common_label(y)
            return Node(value=leaf_value)

        left_idxs, right_idxs = self._split(X[:, best_feature], best_threshold)
        left = self._grow_tree(X[left_idxs, :], y[left_idxs], depth+1)
        right = self._grow_tree(X[right_idxs, :], y[right_idxs], depth+1)
        return Node(best_feature, best_threshold, left, right)
    
    def entropy_from_counts(self, counts):
        total = np.sum(counts, axis=-1, keepdims=True)
        probs = np.divide(
            counts,
            total,
            out=np.zeros_like(counts, dtype=np.float64),
            where=total != 0
        )
        log_probs = np.zeros_like(probs)
        np.log(probs, out=log_probs, where=probs > 0)
        return -np.sum(probs * log_probs, axis=-1)

    def _best_split(self, X, y, feat_idxs):
        n_samples = len(y)

        _, y_encoded = np.unique(y, return_inverse=True)
        n_classes = np.max(y_encoded) + 1

        total_counts = np.bincount(
            y_encoded, minlength=n_classes
        )


        parent_entropy = self.entropy_from_counts(total_counts)

        best_gain = 0.0
        best_feature = None
        best_threshold = None

        for feat_idx in feat_idxs:
            values = X[:, feat_idx]

            order = np.argsort(values)
            sorted_values = values[order]
            sorted_y = y_encoded[order]

            split_positions = np.flatnonzero(
                sorted_values[:-1] < sorted_values[1:]
            )

            if len(split_positions) == 0:
                continue

            one_hot = np.eye(n_classes, dtype=np.int64)[sorted_y]
            cumulative_counts = np.cumsum(one_hot, axis=0)

            left_counts = cumulative_counts[split_positions]
            right_counts = total_counts - left_counts

            left_sizes = split_positions + 1
            right_sizes = n_samples - left_sizes

            left_entropy = self.entropy_from_counts(left_counts)
            right_entropy = self.entropy_from_counts(right_counts)

            child_entropy = (
                left_sizes / n_samples * left_entropy
                + right_sizes / n_samples * right_entropy
            )

            gains = parent_entropy - child_entropy
            best_local_idx = np.argmax(gains)
            gain = gains[best_local_idx]

            if gain > best_gain:
                pos = split_positions[best_local_idx]

                best_gain = gain
                best_feature = feat_idx
                best_threshold = (
                    sorted_values[pos] + sorted_values[pos + 1]
                ) / 2.0

        return best_feature, best_threshold


    def _split(self, X_col, threshold):
        left_idxs = np.argwhere(X_col <= threshold).flatten()
        right_idxs = np.argwhere(X_col > threshold).flatten()
        return left_idxs, right_idxs

    def _calculate_entropy(self, y):
        _, counts = np.unique(y, return_counts=True)
        ps = counts / len(y)
        return -np.sum([p * np.log(p) for p in ps if p>0])

    def _most_common_label(self, y):
        # counting
        seq = {}
        for label in y:
            if label not in seq.keys():
                seq[label] = 1
            else:
                seq[label] += 1

        # max
        max_count = 0
        max_label = None

        for label, count in seq.items():
            if count > max_count:
                max_count = count
                max_label = label

        return max_label

    def predict(self, X):
        return np.array([self._traverse_tree(x, self.root) for x in X])
    
    def _traverse_tree(self, x, node):
        if node.is_leaf_node():
            return node.value

        if x[node.feature] <= node.threshold:
            return self._traverse_tree(x, node.left)
        return self._traverse_tree(x, node.right)

            