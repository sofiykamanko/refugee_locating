"""Form-robust hybrids: boosting without community + a flexible correction g(community).

logit p = logit(boosting) + g(C_now) - g_seen[state, origin]
variants: spline (one flexible natural cubic spline, ridge), avg (mean of linear/log/saturating/quadratic),
maxmin (same forms; placement maximises the worst-case predicted employment across forms, LP).
"""
import numpy as np
from scipy.optimize import minimize, linprog
from scipy.sparse import coo_matrix

from .generator import ORIGIN_IDX, STATES, ORIGINS, outcome_features
from .policy import PolicyModel, assign_exact
from .estimation import C0, C_MEAN, standardise

FORMS = ["linear", "log", "saturating", "quadratic"]
RIDGE = 1.0


def _basis(form, C, knots=None):
    """C: array of community shares (any shape) -> array shape C.shape + (d,)."""
    z = standardise(C)
    if form == "linear":
        return z[..., None]
    if form == "quadratic":
        return np.stack([z, z ** 2], axis=-1)
    if form == "log":
        return (np.log(C + 0.01) - np.log(C_MEAN + 0.01))[..., None]
    if form == "saturating":
        return (1 - np.exp(-C / C_MEAN))[..., None]
    if form == "spline":                                   # natural cubic spline, linear beyond boundary knots
        k = knots
        d = lambda j: (np.maximum(z - k[j], 0) ** 3 - np.maximum(z - k[-1], 0) ** 3) / (k[-1] - k[j])
        cols = [z] + [d(j) - d(len(k) - 2) for j in range(len(k) - 2)]
        return np.stack(cols, axis=-1)
    raise ValueError(form)


def _fit_logit(X, B, y, ridge=RIDGE):
    """Logit of y on [X (free), B (ridge-penalised)]; returns the coefficients of B."""
    n, p = X.shape
    Z = np.column_stack([X, B])
    pen = np.r_[np.zeros(p), np.full(B.shape[1], ridge)]

    def f(w):
        eta = Z @ w
        loss = np.logaddexp(0, eta).sum() - (y * eta).sum() + 0.5 * (pen * w ** 2).sum()
        g = Z.T @ (1 / (1 + np.exp(-eta)) - y) + pen * w
        return loss, g
    w = minimize(f, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 300}).x
    return w[p:]


class _FormHybrid:
    forms = ["spline"]

    def __init__(self, seed=0, features=None):
        self.boost = PolicyModel(seed, "base")

    def fit(self, people, states, y, placed_community):
        self.boost.fit(people, states, y)
        C = placed_community["C"]
        origins = people["country_of_origin"].map(ORIGIN_IDX).to_numpy()
        K, O = len(STATES), len(ORIGINS)
        X = np.column_stack([outcome_features(people).to_numpy(), np.eye(K)[states][:, 1:],
                             np.eye(O)[origins][:, 1:], np.ones(len(y))])
        z = standardise(C)
        self.knots = np.quantile(z, [0.1, 0.35, 0.65, 0.9]) if "spline" in self.forms else None
        self.coef, self.seen = {}, {}
        for f in self.forms:
            B = _basis(f, C, self.knots)
            self.coef[f] = _fit_logit(X, B, np.asarray(y, float))
            g = B @ self.coef[f]
            tot, cnt = np.zeros((K, O)), np.zeros((K, O))
            np.add.at(tot, (states, origins), g)
            np.add.at(cnt, (states, origins), 1)
            g0 = _basis(f, C0, self.knots) @ self.coef[f]
            self.seen[f] = np.where(cnt > 0, tot / np.maximum(cnt, 1), g0)
        self.train_max_c = C.max()
        return self

    def form_matrices(self, people, community):
        origins = people["country_of_origin"].map(ORIGIN_IDX).to_numpy()
        p = np.clip(self.boost.predict_matrix(people), 1e-6, 1 - 1e-6)
        base = np.log(p / (1 - p))
        out = []
        for f in self.forms:
            g = _basis(f, community["C"], self.knots) @ self.coef[f]
            shift = (g - self.seen[f])[:, origins].T
            out.append(1 / (1 + np.exp(-(base + shift))))
        return out

    def predict_matrix(self, people, community):
        return np.mean(self.form_matrices(people, community), axis=0)


class SplineHybrid(_FormHybrid):
    forms = ["spline"]


class AvgHybrid(_FormHybrid):
    forms = FORMS


class MaxminHybrid(_FormHybrid):
    forms = FORMS

    def plan(self, people, community, cap):
        """Assignment maximising min over forms of the summed predicted employment (quotas kept)."""
        mats = self.form_matrices(people, community)
        n, K = mats[0].shape
        F = len(mats)
        nv = n * K + 1
        idx = np.arange(n * K)
        rows_p = np.repeat(np.arange(n), K)                       # person constraints
        A_eq_s = coo_matrix((np.ones(n * K), (n + np.tile(np.arange(K), n), idx)), shape=(n + K, nv))
        A_eq = (coo_matrix((np.ones(n * K), (rows_p, idx)), shape=(n + K, nv)) + A_eq_s).tocsr()
        b_eq = np.r_[np.ones(n), cap]
        # t - sum S_f x <= 0
        rows = np.concatenate([np.full(n * K, f) for f in range(F)] + [np.arange(F)])
        cols = np.concatenate([idx] * F + [np.full(F, n * K)])
        vals = np.concatenate([-m.ravel() for m in mats] + [np.ones(F)])
        A_ub = coo_matrix((vals, (rows, cols)), shape=(F, nv)).tocsr()
        c = np.zeros(nv); c[-1] = -1
        res = linprog(c, A_ub=A_ub, b_ub=np.zeros(F), A_eq=A_eq, b_eq=b_eq,
                      bounds=[(0, 1)] * (n * K) + [(None, None)], method="highs")
        if res.status != 0:
            return assign_exact(np.mean(mats, axis=0), cap)
        x = res.x[: n * K].reshape(n, K)
        return assign_exact(x, cap)                                # rounds the few fractional rows


def register(models):
    models.update({"hybrid_spline": SplineHybrid, "hybrid_avg": AvgHybrid, "hybrid_maxmin": MaxminHybrid})
