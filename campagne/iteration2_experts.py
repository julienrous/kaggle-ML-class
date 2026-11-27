"""Fit separate purchase models according to availability of pre-sale listening history."""
import numpy as np

from experiments import estimator


class ListeningExperts:
    def __init__(self, params, active_column, make_additive):
        self.params = params
        self.active_column = active_column
        self.make_additive = make_additive

    def fit(self, X, y):
        active = X[:, self.active_column] == 1
        self.experts = {}
        for group in (False, True):
            observed = active == group
            # Missing-music users have constant history features within the branch.
            varying = np.any(np.isfinite(X[observed]), axis=0)
            if group or self.params["inactive"] == "boost":
                params = dict(self.params["active_params"])
                if not group:
                    params.update(max_leaf_nodes=self.params["inactive_leaves"], max_iter=120,
                                  min_samples_leaf=45, learning_rate=.075)
                model = estimator({"model":"boost", "params":params}, 2)
            else:
                model = self.make_additive({"C": .1, "bins": self.params["bins"]})
            model.fit(X[observed][:, varying], y[observed])
            self.experts[group] = model, varying
        return self

    def predict_proba(self, X):
        active = X[:, self.active_column] == 1
        scores = np.empty((len(X), 2))
        for group, (model, varying) in self.experts.items():
            rows = active == group
            if rows.any():
                scores[rows] = model.predict_proba(X[rows][:, varying])
        return scores
