"""
src/heads.py
------------
Classification heads that sit on top of Perch embeddings/logits.

Week 1 uses only the sigmoid baseline (no learned head).
Week 3 will add MLP and ProtoSSM heads for the ablation.

All heads share the same interface:
    fit(X_train, Y_train) → self
    predict(X_test)       → float32 ndarray (n_samples, n_classes)
"""

from __future__ import annotations

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    return np.where(
        x >= 0,
        1.0 / (1.0 + np.exp(-x)),
        np.exp(x) / (1.0 + np.exp(x)),
    ).astype(np.float32)


class SigmoidBaseline:
    """
    Week 1 baseline: apply sigmoid directly to Perch logits.

    No learning involved — this is the pure pretrained Perch signal.
    It represents the ceiling we get for free before any fine-tuning.

    Usage
    -----
    head = SigmoidBaseline()
    probs = head.predict(scores_raw)   # scores_raw: (n, n_classes) logits
    """

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "SigmoidBaseline":
        # No parameters to learn
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(X)

    def __repr__(self) -> str:
        return "SigmoidBaseline()"


class MLPHead:
    """
    Week 3: a small MLP trained on Perch embeddings per class.

    Wraps sklearn's MLPClassifier with sensible defaults for this task.
    Trained independently per species (one-vs-rest), which is slow but
    gives the clearest ablation signal.

    Parameters
    ----------
    hidden_sizes : tuple
        Hidden layer sizes. (256, 128) is a good starting point.
    max_iter : int
        Training epochs. Use 200 for submission, 500 for CV.
    """

    def __init__(
        self,
        hidden_sizes: tuple = (256, 128),
        max_iter: int = 200,
        random_state: int = 42,
    ):
        self.hidden_sizes   = hidden_sizes
        self.max_iter       = max_iter
        self.random_state   = random_state
        self._models: dict  = {}

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "MLPHead":
        from sklearn.neural_network import MLPClassifier
        from sklearn.preprocessing  import StandardScaler

        self._scaler = StandardScaler()
        Xs = self._scaler.fit_transform(X)

        n_classes = Y.shape[1]
        for c in range(n_classes):
            if Y[:, c].sum() < 2:
                self._models[c] = None
                continue
            clf = MLPClassifier(
                hidden_layer_sizes   = self.hidden_sizes,
                activation           = "relu",
                max_iter             = self.max_iter,
                early_stopping       = True,
                validation_fraction  = 0.15,
                n_iter_no_change     = 15,
                random_state         = self.random_state,
                learning_rate_init   = 5e-4,
                alpha                = 0.005,
            )
            clf.fit(Xs, Y[:, c])
            self._models[c] = clf

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs        = self._scaler.transform(X)
        n_classes = len(self._models)
        probs     = np.zeros((len(X), n_classes), dtype=np.float32)

        for c, clf in self._models.items():
            if clf is None:
                probs[:, c] = 0.0
            else:
                probs[:, c] = clf.predict_proba(Xs)[:, 1]

        return probs

    def __repr__(self) -> str:
        return f"MLPHead(hidden={self.hidden_sizes}, max_iter={self.max_iter})"
