import numpy as np
from refugee_sim.generator import capacities, sample_attributes, assign_states, GroundTruth, initial_stock
from refugee_sim.estimation import C0
from refugee_sim.policy import MODELS
from refugee_sim.simulation import placed_community


def _fit(name):
    rng = np.random.default_rng(0)
    people = sample_attributes(1500, rng)
    states = assign_states(1500, rng, mode="exact")
    y = (rng.random(1500) < 0.4).astype(int)
    C = C0; R = np.zeros_like(C0)
    return MODELS[name](0).fit(people, states, y, placed_community(people, states, C, R)), C, R


def test_forms_predict_and_plan():
    people = sample_attributes(200, np.random.default_rng(1))
    cap = capacities(200)
    for name in ["hybrid_spline", "hybrid_avg", "hybrid_maxmin"]:
        m, C, R = _fit(name)
        P = m.predict_matrix(people, {"C": C, "R": R})
        assert P.shape == (200, 16) and np.isfinite(P).all() and P.min() >= 0 and P.max() <= 1
    pi = m.plan(people, {"C": C, "R": R}, cap)
    assert (np.bincount(pi, minlength=16) == cap).all()
