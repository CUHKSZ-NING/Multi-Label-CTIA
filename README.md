# MetaLink for Multi-Label Computerized Tongue Image Analysis

MetaLink tackles multi-label learning when some labels are much rarer than others. Each node in its linked ensemble generates meta-features for the next node and trains a meta-classifier. This architecture captures higher-order label dependencies and addresses imbalance at the meta level. The associated paper studies computerized tongue image analysis.

**Paper** · [MetaLink: An imbalanced multi-label classification approach for automatic tongue diagnosis](https://doi.org/10.1016/j.eswa.2025.130526) · *Expert Systems with Applications*, 2026

## Installation

Install directly from GitHub.

```bash
python -m pip install "git+https://github.com/CUHKSZ-NING/Multi-Label-CTIA.git"
```

For a local checkout, run this command from the repository root.

```bash
python -m pip install '.'
```

## Quickstart

```python
import random

import numpy as np
from sklearn.datasets import make_multilabel_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from multi_label_ctia import MetaLink

random.seed(7)
np.random.seed(7)

X, y = make_multilabel_classification(
    n_samples=160, n_features=8, n_classes=3, n_labels=1, random_state=7,
)
X_train, X_test, y_train, _ = train_test_split(X, y, test_size=0.25, random_state=7)
model = MetaLink(
    base_estimators=[LogisticRegression(max_iter=500)],
    meta_estimator=LogisticRegression(max_iter=500),
    n_loops=2,
)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)
print(predictions.shape, probabilities.shape)
```

Existing scripts can still use `from MetaLink import MetaLink`.

## Inputs and outputs

- `X` is a dense numeric array of shape `(n_samples, n_features)`. `y` is a binary indicator matrix of shape `(n_samples, n_labels)`, with one column per label.
- `predict_proba(X)` returns one positive-class probability per label. `predict(X)` applies a threshold of `0.5` to each column. Both outputs have shape `(n_samples, n_labels)`.
- Supply a nonempty `base_estimators` list and a `meta_estimator`. Each estimator must support `fit` and `predict_proba` for binary targets. The default five-fold procedure needs both target classes for each label in the fitted folds.

## Reproducing the paper

The repository provides the [MetaLink implementation](MetaLink.py) and a [tongue dataset archive](tongue_dataset.zip). Consult the paper for the feature definition, label order, and evaluation protocol. The Quickstart uses synthetic feature vectors and runs independently of the archive.

## Citation

```bibtex
@article{lin2026metalink,
  title = {MetaLink: An imbalanced multi-label classification approach for automatic tongue diagnosis},
  author = {Lin, Huangbo and Ning, Zhihan and Zhang, David and Men, Shaoyang},
  journal = {Expert Systems with Applications},
  year = {2026},
  volume = {302},
  pages = {130526},
  doi = {10.1016/j.eswa.2025.130526}
}
```

## License

[MIT](LICENSE)
