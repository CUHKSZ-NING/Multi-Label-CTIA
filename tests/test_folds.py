import unittest
from unittest.mock import patch

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeClassifier

from multi_label_ctia import MetaLink


class FoldTests(unittest.TestCase):
    def test_holdout_labels_cannot_change_own_meta_features(self):
        X = np.random.default_rng(8).normal(size=(50, 4))
        y = np.array([[0, 1], [1, 0]] * 25)

        def capture(labels):
            class Recorder:
                def fit(self, features, target):
                    self.rows = features.copy()

            model = MetaLink([DecisionTreeClassifier(random_state=3)], Recorder(), n_loops=3)
            with patch("MetaLink.MultilabelStratifiedKFold",
                       side_effect=lambda n_splits, shuffle: KFold(n_splits)):
                model.fit(X, labels)
            return [node[0].rows[:10] for node in model.meta_classifiers]

        first = capture(y)
        y[:10] = 1 - y[:10]
        np.testing.assert_allclose(first, capture(y))

    def test_one_label_has_one_probability_column(self):
        X = np.arange(60).reshape(20, 3)
        model = MetaLink([DecisionTreeClassifier()], DecisionTreeClassifier(), n_loops=2)
        model.fit(X, X[:, :1] % 2)
        self.assertEqual(model.predict_proba(X).shape, (20, 1))

    def test_rare_and_constant_labels(self):
        X = np.arange(80).reshape(20, 4)
        y = np.tile([0, 1, 0], (20, 1))
        y[0, 2] = 1
        model = MetaLink([LogisticRegression()], LogisticRegression(), n_loops=2)
        model.fit(X, y)
        probabilities = model.predict_proba(X)
        np.testing.assert_allclose(probabilities[:, :2], y[:, :2])
        self.assertTrue(np.isfinite(probabilities).all())
