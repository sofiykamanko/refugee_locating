"""Can the community effect be learned from the algorithm's own data? (workstream A, step 5)

An analyst who suspects a linear community effect fits a logit on all observed placements:
    employed ~ personal characteristics + state + origin + z
where z is the co-national share each person met when placed, standardised with the moments
of the starting community matrix (observable from Destatis). The coefficient of z estimates delta.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .generator import ORIGIN_IDX, STATES, initial_community_matrix, outcome_features

C0 = initial_community_matrix()
C_MEAN, C_SD = C0.mean(), C0.std()


def standardise(C):
    return (C - C_MEAN) / C_SD


def fit_delta(people, states, y, C_placed):
    """Logit coefficient of z, with characteristics, state and origin as controls."""
    origins = people["country_of_origin"].map(ORIGIN_IDX).to_numpy()
    X = np.column_stack([
        outcome_features(people).to_numpy(),
        np.eye(len(STATES))[states][:, 1:],                  # state dummies
        np.eye(len(ORIGIN_IDX))[origins][:, 1:],             # origin dummies
        standardise(C_placed),
    ])
    return LogisticRegression(C=np.inf, max_iter=2000).fit(X, y).coef_[0, -1]


def estimate_delta(history):
    """history: list of (people, states, y, {"C": share met, ...}) as kept by simulate()."""
    return fit_delta(pd.concat([h[0] for h in history], ignore_index=True),
                     np.concatenate([h[1] for h in history]),
                     np.concatenate([h[2] for h in history]),
                     np.concatenate([h[3]["C"] for h in history]))


def fit_community_curve(people, states, y, C_placed, n_knots=5):
    """Like fit_delta, but the community effect is a cubic spline in z instead of a straight line.
    Beyond the observed range the spline continues as a straight line (extrapolation="linear").
    Returns f(z) on the logit scale."""
    from sklearn.preprocessing import SplineTransformer
    origins = people["country_of_origin"].map(ORIGIN_IDX).to_numpy()
    z = standardise(C_placed)[:, None]
    spline = SplineTransformer(n_knots=n_knots, degree=3, extrapolation="linear").fit(z)
    basis = spline.transform(z)
    X = np.column_stack([
        outcome_features(people).to_numpy(),
        np.eye(len(STATES))[states][:, 1:],
        np.eye(len(ORIGIN_IDX))[origins][:, 1:],
        basis,
    ])
    coef = LogisticRegression(C=1e4, max_iter=3000).fit(X, y).coef_[0, -basis.shape[1]:]
    return lambda z_: spline.transform(np.asarray(z_).reshape(-1, 1)) @ coef
