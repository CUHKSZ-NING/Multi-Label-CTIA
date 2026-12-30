from copy import deepcopy

import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from sklearn.model_selection import KFold


def _folds(X, y):
    if y.shape[1] == 1:
        return KFold(n_splits=min(5, len(X)), shuffle=True).split(X)
    return MultilabelStratifiedKFold(n_splits=min(5, len(X)), shuffle=True).split(X, y)


class _ConstantLabel:
    """A training fold with a single observed class has a known probability."""

    def __init__(self, label):
        self.label = label

    def predict_proba(self, X):
        return np.tile([1 - self.label, self.label], (len(X), 1))


def _fit_binary(estimator, X, y):
    if np.all(y == y[0]):
        return _ConstantLabel(int(y[0]))
    model = deepcopy(estimator)
    model.fit(X, y)
    return model


def _meta_features(history):
    # Each prediction is indexed by sample, estimator, then label.
    mean = np.mean(history, axis=0)
    features = np.concatenate((
        mean,
        mean.sum(axis=2, keepdims=True),
        np.minimum(mean, 1 - mean).sum(axis=2, keepdims=True),
        np.std(history, axis=0),
    ), axis=2)
    return features.reshape(len(mean), -1)


class MetaLink(object):
    def __init__(self, base_estimators=None, meta_estimator=None, n_loops=10, weight_decay=0.9):
        self.base_estimators = base_estimators
        self.meta_estimator = meta_estimator
        self.n_loops = n_loops
        self.weight_decay = weight_decay
        self.base_classifiers = []
        self.meta_classifiers = []
        self.n_labels = -1
        self.n_estimators = len(self.base_estimators or [])

    def _fit_node(self, X, y):
        return [[_fit_binary(estimator, X, target) for target in y.T]
                for estimator in self.base_estimators]

    @staticmethod
    def _node_scores(models, X):
        return np.stack([np.column_stack([clf.predict_proba(X)[:, 1] for clf in group])
                         for group in models], axis=1)

    def _fit_chain(self, X, y, X_holdout):
        """Keep the entire chain inside one outer training fold."""
        train_history, held_history = [], []
        chain, features = [], []
        train_inputs, held_inputs = X, X_holdout
        for i in range(self.n_loops):
            models = self._fit_node(train_inputs, y)
            chain.append(models)
            held_history.append(self._node_scores(models, held_inputs))
            features.append(_meta_features(held_history))
            if i + 1 == self.n_loops:
                break

            # Build the next node's training features without using any
            # observations or labels from the outer holdout.
            scores = np.empty((len(X), self.n_estimators, self.n_labels))
            for train, valid in _folds(X, y):
                local = self._fit_node(train_inputs[train], y[train])
                scores[valid] = self._node_scores(local, train_inputs[valid])
            train_history.append(scores)
            train_inputs = np.column_stack((X, _meta_features(train_history)))
            held_inputs = np.column_stack((X_holdout, features[-1]))
        return chain, features

    def fit(self, X, y):
        if self.n_loops < 1 or not self.n_estimators or self.meta_estimator is None:
            raise ValueError("Provide base estimators, a meta estimator and at least one loop")
        self.n_labels = y.shape[1]
        width = self.n_estimators * (2 * self.n_labels + 2)
        features = np.empty((self.n_loops, len(X), width))
        self.base_classifiers = []
        if len(X) < 3:
            raise ValueError("At least three rows are required for nested folds")
        for train, held in _folds(X, y):
            chain, scores = self._fit_chain(X[train], y[train], X[held])
            self.base_classifiers.append(chain)
            features[:, held, :] = scores
        self.meta_classifiers = [
            [_fit_binary(self.meta_estimator, rows, target) for target in y.T]
            for rows in features
        ]
        return self

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

    def predict_proba(self, X):
        total = np.zeros((len(X), self.n_labels))
        for chain in self.base_classifiers:
            history = []
            inputs = X
            for models, meta in zip(chain, self.meta_classifiers):
                history.append(self._node_scores(models, inputs))
                features = _meta_features(history)
                total += np.column_stack([clf.predict_proba(features)[:, 1] for clf in meta])
                inputs = np.column_stack((X, features))
        return total / (len(self.base_classifiers) * self.n_loops)
