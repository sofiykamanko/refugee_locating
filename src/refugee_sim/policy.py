"""Policy model (gradient boosting) and capacity-constrained matching.

Moved from refugee_experiments_v2.ipynb, section 3.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingClassifier

from .generator import ORIGINS, RELIGION, STATES

ORIGIN_IDX = {o: i for i, o in enumerate(ORIGINS)}
EDU_IDX = {"low": 0, "medium": 1, "high": 2}
GER_IDX = {"none": 0, "poorly": 1, "fairly": 2, "good": 3}
REL_IDX = {r: i for i, r in enumerate(RELIGION)}


USE_RELIGION = False   # 11.11 used religion as a feature; switched off by default (not in the ground truth)


def encode(people):
    """Observable attributes as a numeric matrix. Columns 2 (origin) and 8 (religion) are categorical."""
    religion = people["religion"].map(REL_IDX) if USE_RELIGION else np.zeros(len(people))
    return np.column_stack([
        (people["sex"] == "male").astype(int),
        people["age"],
        people["country_of_origin"].map(ORIGIN_IDX),
        people["education_level"].map(EDU_IDX),
        people["school_years"],
        people["vocational_training"].astype(int),
        people["german_speaking"].map(GER_IDX),
        people["free_case"].astype(int),
        religion,
    ]).astype(float)


# What the model sees about the co-national community in a state (workstream A).
#   base              nothing: the model only sees the person and the state
#   community         share of co-nationals among all foreigners in the state, C[state, origin]
#   community_recent  the same plus the share of last round's arrivals, R[state, origin]
# Raw shares are used: tree models do not need the standardised z of the ground truth.
FEATURE_SETS = {"base": (), "community": ("C",), "community_recent": ("C", "R")}


class PolicyModel:
    """P(employed | X, state[, community]), trained only on observed (X, state, outcome).

    features  key of FEATURE_SETS; community values are appended after the state column.
    """

    def __init__(self, seed=0, features="base"):
        self.features = features
        # column 9 (state) is appended to encode(); categorical = origin, religion, state
        self.clf = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50,
            categorical_features=[2, 8, 9], early_stopping=False, random_state=seed)

    def fit(self, people, states, y, placed_community=None):
        """placed_community  {"C": n, "R": n}: shares each person met in the state they were placed in."""
        X = np.column_stack([encode(people), states]
                            + [placed_community[f] for f in FEATURE_SETS[self.features]])
        self.clf.fit(X, y)
        return self

    def predict_matrix(self, people, community=None):
        """n x 16 matrix of predicted employment probabilities.

        community  {"C": 16 x 9, "R": 16 x 9} shares at the time of placement
        """
        # CHANGED (speed): one predict_proba call on all 16 x n rows instead of 16 calls
        base = encode(people)
        n, K = len(base), len(STATES)
        origins = people["country_of_origin"].map(ORIGIN_IDX).to_numpy()
        # row k*n + i is person i in state k, so community[f][:, origins] (K x n) is flattened row-wise
        stacked = np.column_stack([np.tile(base, (K, 1)), np.repeat(np.arange(K), n)]
                                  + [community[f][:, origins].reshape(-1) for f in FEATURE_SETS[self.features]])
        return self.clf.predict_proba(stacked)[:, 1].reshape(K, n).T


def assign_exact_scipy(scores, cap):
    """27.10 version, kept for the check below: n x n slot matrix, cost grows ~ n^3."""
    slots = np.repeat(np.arange(len(cap)), cap)
    rows, cols = linear_sum_assignment(-scores[:, slots])
    out = np.empty(scores.shape[0], dtype=int)
    out[rows] = slots[cols]
    return out


# CHANGED (speed): exact transportation solver on the n x 16 problem (successive shortest paths)
def assign_fast(scores, cap):
    scores = np.asarray(scores, float)
    n, K = scores.shape
    cap = np.asarray(cap)
    assert cap.sum() == n
    idx = np.arange(n)
    a = scores.argmax(axis=1)                   
    counts = np.bincount(a, minlength=K)
    excess = counts - cap

    def row(s):
        """Cheapest loss of moving one person currently in state s to each state t, and who."""
        members = np.flatnonzero(a == s)
        if members.size == 0:
            return np.full(K, np.inf), np.full(K, -1)
        block = scores[members, s][:, None] - scores[members]   # |s| x K
        j = block.argmin(axis=0)
        w = block[j, np.arange(K)]
        w[s] = np.inf
        return w, members[j]

    W = np.empty((K, K)); who = np.empty((K, K), dtype=int)
    for s in range(K):
        W[s], who[s] = row(s)
    ar = np.arange(K)

    while True:
        over = np.flatnonzero(excess > 0)
        if over.size == 0:
            break
        under = np.flatnonzero(excess < 0)
        # Bellman-Ford from all overfull states (no negative cycles by construction)
        dist = np.full(K, np.inf)
        dist[over] = 0.0
        pred = np.full(K, -1)
        for _ in range(K):
            cand = dist[:, None] + W
            best_s = cand.argmin(axis=0)
            best = cand[best_s, ar]
            improve = best < dist - 1e-15
            if not improve.any():
                break
            dist[improve] = best[improve]
            pred[improve] = best_s[improve]
        sink = under[dist[under].argmin()]
        hops, t = [], sink
        while pred[t] != -1:
            hops.append((pred[t], t))
            t = pred[t]
        src = t
        touched = set()
        for s_, t_ in hops:
            a[who[s_, t_]] = t_
            touched.update((s_, t_))
        excess[src] -= 1
        excess[sink] += 1
        for s_ in touched:                 
            W[s_], who[s_] = row(s_)
    return a


def assign_exact(scores, cap):
    """Maximum-weight assignment of n people to states with capacities cap (same optimum as the scipy version)."""
    return assign_fast(scores, cap)


# ---------------------------------------------------------------------------
# Forward-looking placement (workstream A, step 3)
# ---------------------------------------------------------------------------
# A greedy placement maximises this cohort's employment only. Every placement also raises the
# co-national share C[state, origin], which changes the chances of the next arrivals of that
# origin in that state. The forward-looking placement adds this effect for `lookahead` future
# rounds, assuming each of them sends as many people of each origin to each state as this one.
#
#   future employment  F = lookahead * sum_{s,o} n[s,o] * slope[s,o] * dC[s,o] * n[s,o]
#   bonus for placing one more person of origin o in s = dF/dn = 2 * lookahead * n * slope * dC
#
# F is concave in n (slope < 0) or convex (slope > 0), so it is optimised with Frank-Wolfe steps:
# each step solves a greedy placement on the current gradient and moves n a shrinking step towards it.
# Effects of a state's growing total of foreigners on the other origins there are ignored.

def community_slope(predict, people, C, eps=0.01):
    """16 x 9 matrix: change in mean predicted employment per unit of co-national share C,
    for the people of each origin in this cohort, in each state (central difference).

    predict  function C -> n x 16 matrix of employment probabilities (model or truth)
    """
    origins = people["country_of_origin"].map(ORIGIN_IDX).to_numpy()
    slope = np.zeros_like(C)
    for o in np.unique(origins):
        up, down = C.copy(), C.copy()
        up[:, o] += eps
        down[:, o] = np.maximum(down[:, o] - eps, 0.0)
        step = (up - down)[:, o]
        rows = origins == o
        slope[:, o] = ((predict(up)[rows] - predict(down)[rows]).mean(axis=0)) / step
    return slope


def share_increase(N, T, scale):
    """16 x 9 matrix: increase of C[state, origin] when one more simulated person is placed there."""
    T = T[:, None]
    return scale * (T - N) / (T * (T + scale))


def assign_forward(scores, cap, origins, slope, dC, lookahead, iterations=30):
    """Placement that maximises this cohort's scores plus the community effect on future cohorts.

    lookahead = 0 gives the greedy assign_exact().
    """
    pi = assign_exact(scores, cap)
    if lookahead == 0:
        return pi
    weight = 2 * lookahead * slope * dC                       # 16 x 9, bonus per placed co-national
    counts = np.zeros_like(slope)
    np.add.at(counts, (pi, origins), 1)
    for k in range(1, iterations + 1):
        pi = assign_exact(scores + (weight * counts)[:, origins].T, cap)
        target = np.zeros_like(counts)
        np.add.at(target, (pi, origins), 1)
        counts += 2 / (k + 2) * (target - counts)
    return assign_exact(scores + (weight * counts)[:, origins].T, cap)


# ---------------------------------------------------------------------------
# Other model classes (workstream A, step 6)
# ---------------------------------------------------------------------------
# Both have the PolicyModel interface: fit(people, states, y, placed_community), predict_matrix(people, community).

class HybridModel:
    """Gradient boosting for person x state effects + an explicit linear community term.

    logit p = logit(boosting(X, state)) + delta_hat * (z_now - z_seen[state, origin])
    The boosting model is trained without community inputs, so it learns each state and origin at
    the community level its training data met (z_seen). delta_hat comes from a logit on the same
    data (estimation.fit_delta). Unlike trees, the linear term extrapolates to communities never seen.
    """

    def __init__(self, seed=0, features=None):
        self.boost = PolicyModel(seed, "base")

    def fit(self, people, states, y, placed_community):
        from .estimation import fit_delta, standardise
        self.boost.fit(people, states, y)
        self.delta_hat = fit_delta(people, states, y, placed_community["C"])
        origins = people["country_of_origin"].map(ORIGIN_IDX).to_numpy()
        K, O = len(STATES), len(ORIGINS)
        total, count = np.zeros((K, O)), np.zeros((K, O))
        np.add.at(total, (states, origins), standardise(placed_community["C"]))
        np.add.at(count, (states, origins), 1)
        from .estimation import C0
        self.z_seen = np.where(count > 0, total / np.maximum(count, 1), standardise(C0))
        return self

    def predict_matrix(self, people, community):
        from .estimation import standardise
        origins = people["country_of_origin"].map(ORIGIN_IDX).to_numpy()
        p = np.clip(self.boost.predict_matrix(people), 1e-6, 1 - 1e-6)
        shift = self.delta_hat * (standardise(community["C"]) - self.z_seen)[:, origins].T
        return 1 / (1 + np.exp(-(np.log(p / (1 - p)) + shift)))


class LassoModel:
    """L1-penalised logit (as in Ahani et al. 2021): characteristics, state, origin, z,
    and characteristic x state interactions."""

    def __init__(self, seed=0, features=None, C=0.05):
        from sklearn.linear_model import LogisticRegression
        self.clf = LogisticRegression(l1_ratio=1.0, C=C, solver="liblinear", max_iter=500)

    @staticmethod
    def design(people, states, C_placed):
        from .estimation import standardise
        from .generator import outcome_features
        X = outcome_features(people).to_numpy()
        S = np.eye(len(STATES))[states]
        origins = people["country_of_origin"].map(ORIGIN_IDX).to_numpy()
        inter = (X[:, :, None] * S[:, None, :]).reshape(len(X), -1)
        return np.column_stack([X, S, np.eye(len(ORIGINS))[origins], standardise(C_placed)[:, None], inter])

    def fit(self, people, states, y, placed_community):
        self.clf.fit(self.design(people, states, placed_community["C"]), y)
        return self

    def predict_matrix(self, people, community):
        n, K = len(people), len(STATES)
        origins = people["country_of_origin"].map(ORIGIN_IDX).to_numpy()
        rows = [self.design(people, np.full(n, k), community["C"][k, origins]) for k in range(K)]
        return self.clf.predict_proba(np.vstack(rows))[:, 1].reshape(K, n).T


class SplineHybridModel:
    """Like HybridModel, but the community term is a spline f(z) instead of delta_hat * z:
    explicit (extrapolates linearly beyond the data) yet able to bend.

    logit p = logit(boosting(X, state)) + f(z_now) - f_seen[state, origin]
    f_seen = mean of f over the training rows of that state and origin.
    """

    def __init__(self, seed=0, features=None):
        self.boost = PolicyModel(seed, "base")

    def fit(self, people, states, y, placed_community):
        from .estimation import C0, fit_community_curve, standardise
        self.boost.fit(people, states, y)
        self.curve = fit_community_curve(people, states, y, placed_community["C"])
        origins = people["country_of_origin"].map(ORIGIN_IDX).to_numpy()
        K, O = len(STATES), len(ORIGINS)
        total, count = np.zeros((K, O)), np.zeros((K, O))
        np.add.at(total, (states, origins), self.curve(standardise(placed_community["C"])))
        np.add.at(count, (states, origins), 1)
        fallback = self.curve(standardise(C0).ravel()).reshape(K, O)
        self.f_seen = np.where(count > 0, total / np.maximum(count, 1), fallback)
        return self

    def predict_matrix(self, people, community):
        from .estimation import standardise
        origins = people["country_of_origin"].map(ORIGIN_IDX).to_numpy()
        p = np.clip(self.boost.predict_matrix(people), 1e-6, 1 - 1e-6)
        f_now = self.curve(standardise(community["C"]).ravel()).reshape(community["C"].shape)
        shift = (f_now - self.f_seen)[:, origins].T
        return 1 / (1 + np.exp(-(np.log(p / (1 - p)) + shift)))


MODELS = {"gbm": PolicyModel, "hybrid": HybridModel, "lasso": LassoModel, "spline": SplineHybridModel}
