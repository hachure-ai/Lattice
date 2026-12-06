"""Cost-sensitive decisions from fitted classifier probabilities."""

import numpy as np
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_consistent_length


class CostSensitiveDecision:
    """Choose the action with the lowest expected cost for each sample.

    Cost rows follow the fitted classifier's class order. Columns are actions
    and default to the same class order. Give explicit actions to add choices
    such as human review. For a labeled DataFrame, both axes must match the
    specified classes and action order. Ties go to the first action.
    """

    def __init__(self, classifier, costs, *, actions=None):
        self.classifier = classifier
        self.costs = costs
        self.actions = actions

    def _expected_costs(self, X):
        if not hasattr(self.classifier, "classes_"):
            raise NotFittedError("Fit the classifier before evaluating decision costs.")
        classes = np.asarray(self.classifier.classes_)
        if classes.ndim != 1 or not len(classes):
            raise ValueError("The classifier must expose a nonempty vector of fitted classes.")
        actions = classes if self.actions is None else np.asarray(self.actions, dtype=object)
        if actions.ndim != 1 or not len(actions) or len(set(actions)) != len(actions):
            raise ValueError("actions must be a nonempty vector of distinct labels.")
        costs = np.asarray(self.costs, dtype=np.float64)
        if costs.shape != (len(classes), len(actions)) or not np.isfinite(costs).all():
            raise ValueError("Supply one finite cost per true class and action.")
        if hasattr(self.costs, "columns") and hasattr(self.costs, "index") and (
            not np.array_equal(self.costs.index, classes) or not np.array_equal(self.costs.columns, actions)
        ):
            raise ValueError("Cost DataFrame labels must match the fitted classes and action order.")

        probabilities = np.asarray(self.classifier.predict_proba(X), dtype=np.float64)
        check_consistent_length(X, probabilities)
        if (
            probabilities.ndim != 2 or probabilities.shape[1] != len(classes)
            or not np.isfinite(probabilities).all() or np.any(probabilities < 0)
            or not np.allclose(probabilities.sum(axis=1), 1.0)
        ):
            raise ValueError("The classifier must return finite probability rows in class order.")
        return probabilities @ costs, actions

    def predict_expected_cost(self, X) -> np.ndarray:
        """Return an expected cost per row and action, in action order."""
        expected, _ = self._expected_costs(X)
        return expected

    def predict(self, X) -> np.ndarray:
        """Return the minimum-cost action for each input row."""
        expected, actions = self._expected_costs(X)
        return actions[expected.argmin(axis=1)]
