import numpy as np

from square_assembly.scripts.select_stg_states import phase_of, select


def _s(x, y, z):
    s = np.zeros(45)
    s[10:13] = x, y, z
    return s


def test_phase_of():
    assert phase_of(_s(0, 0, 0.83)) == "table"
    assert phase_of(_s(0.0, 0.0, 0.95)) == "lifted"
    assert phase_of(_s(0.23, 0.10, 0.90)) == "at_peg"


def test_select_caps_per_episode():
    eps = {f"demo_{i}": np.stack([_s(0.23, 0.10, 0.90)] * 100) for i in range(2)}
    out = select(eps, 10, 3, np.random.default_rng(0))
    assert len([o for o in out if o[2] == "at_peg"]) == 6
    assert all(t >= 20 for _, t, _ in out)
