'''D1 segregation map on synthetic placement logs (no simulation needed).'''
import numpy as np
import pandas as pd

from refugee_sim.generator import ORIGINS, STATES, STATE_QUOTA, normalise
from refugee_sim.segregation import effective_states, origin_shares, segregation_long


def fake_run(key, delta, counts):
    """counts[round, state, origin] -> run table with the place__ columns of simulation.simulate."""
    cols = [f'place__{s}__{o}' for s in STATES for o in ORIGINS]
    df = pd.DataFrame(counts.reshape(len(counts), -1), columns=cols)
    df.insert(0, 'round', np.arange(1, len(counts) + 1))
    df.insert(0, 'delta', delta)
    df.insert(0, 'run_key', key)
    return df


def test_segregation_metrics():
    q = normalise(STATE_QUOTA)
    quota = np.tile((q * 10_000)[None, :, None], (3, 1, len(ORIGINS)))          # placements exactly at quota
    packed = np.zeros_like(quota)
    packed[:, 0, :] = 1000                                                       # everyone to the first state

    shares = origin_shares(quota)
    assert np.allclose(shares.sum(axis=1), 1)
    assert np.allclose(shares[-1][:, 0], q)
    assert np.allclose(effective_states(shares), 1 / (q ** 2).sum())             # about 8.9 under quota
    assert np.allclose(effective_states(origin_shares(packed)), 1)

    results = pd.concat([fake_run('a', 0.0, quota), fake_run('b', 0.3, packed)], ignore_index=True)
    long = segregation_long(results, by=('delta',))
    assert set(long['delta']) == {0.0, 0.3}
    assert set(long['round']) == {1, 2, 3}
    last = long[long['round'] == 3]
    assert np.allclose(last[last['delta'] == 0.0]['ratio'], 1)
    first_state = last[(last['delta'] == 0.3) & (last['state'] == STATES[0])]
    assert np.allclose(first_state['ratio'], 1 / q[0])                           # whole origin in one state

    stock = origin_shares(quota, kind='stock', stock0=np.ones((len(STATES), len(ORIGINS))), scale=1)
    assert stock.shape[0] == 4 and np.allclose(stock[0], 1 / len(STATES))        # index 0 = initial stock
