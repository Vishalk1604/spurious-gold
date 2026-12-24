"""log(V_true / V_hull) as a straight-line function of the logs of a few hull measurements."""
import numpy as np


class LogLinear:
    """Least squares with a small ridge penalty on the slopes. The line is followed up
    to `reach` times past the range seen in fitting and held flat beyond, so an unfamiliar
    shape cannot run away with it."""

    def __init__(self, ridge=0.1, reach=1.5):
        self.ridge, self.reach = ridge, reach

    def fit(self, X, y):
        L = np.log(np.asarray(X, float))
        y = np.asarray(y, float)
        self.lo_, self.hi_ = L.min(0) - np.log(self.reach), L.max(0) + np.log(self.reach)
        mean, ymean = L.mean(0), y.mean()
        C = L - mean
        self.coef_ = np.linalg.solve(C.T @ C + self.ridge * np.eye(C.shape[1]), C.T @ (y - ymean))
        self.intercept_ = ymean - mean @ self.coef_
        return self

    def predict(self, X):
        L = np.log(np.maximum(np.asarray(X, float), 1e-9))
        return np.clip(L, self.lo_, self.hi_) @ self.coef_ + self.intercept_
