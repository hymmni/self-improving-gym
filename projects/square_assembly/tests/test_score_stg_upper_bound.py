import numpy as np

from square_assembly.scripts.score_stg_upper_bound import (
    crps_discrete,
    discounted_success_return,
    episode_bootstrap,
    explained_variance,
    nll_discrete,
)


def _point(k, n=20):
    p = np.zeros(n)
    p[k] = 1.0
    return p


def test_crps_point_mass_zero():
    assert crps_discrete(_point(5), 5.0) == 0.0


def test_crps_shifted():
    assert np.isclose(crps_discrete(_point(8), 5.0), 3.0)


def test_nll_clip():
    p = _point(19)
    assert np.isclose(nll_discrete(p, 100.0), 0.0)        # bin 범위 밖 y는 마지막 bin으로 자른다
    assert np.isclose(nll_discrete(p, 3.0), -np.log(1e-12))


def test_discounted_return_failure_zero():
    assert np.all(discounted_success_return(np.array([1, 5, 30]), False) == 0)
    assert np.allclose(discounted_success_return(np.array([0, 2]), True), [1.0, 0.999 ** 2])


def test_explained_variance_perfect():
    x = np.array([0.1, 0.5, 0.9, 0.3])
    assert explained_variance(x, x) == 1.0


def test_bootstrap_resamples_episodes():
    lo, hi = episode_bootstrap({"a": np.zeros(10), "b": np.ones(10)}, np.mean, n=2000, seed=0)
    assert 0 <= lo < 0.5 < hi <= 1
