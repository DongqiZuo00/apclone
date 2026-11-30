import numpy as np

from apclone import stats


def test_sample_size_matches_the_research_plan_table():
    assert stats.n_per_type(0.05, 0.05) == 16
    assert stats.n_per_type(0.08, 0.05) == 41
    assert stats.n_per_type(0.03, 0.05) == 6
    assert stats.n_per_type(0.05, 0.08) == 7
    assert stats.n_per_type(0.08, 0.08) == 16


def test_signflip_exact():
    assert stats.signflip_pvalue([1, 1, 1], "greater") == 1 / 8
    assert stats.signflip_pvalue([1, 1, 1], "two-sided") == 2 / 8
    assert stats.signflip_pvalue([0.0, 0.0], "two-sided") == 1.0


def test_holm():
    adj = stats.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_kappa_and_tost():
    assert stats.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert stats.cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]) == -1.0
    assert stats.tost_equivalent(-0.01, 0.02, 0.05)
    assert not stats.tost_equivalent(-0.01, 0.06, 0.05)


def test_cluster_bootstrap_brackets_mean():
    rng = np.random.default_rng(0)
    x = rng.normal(0.3, 0.1, 40)
    lo, hi = stats.bootstrap_mean_ci(x, np.repeat(np.arange(10), 4), n_boot=500)
    assert lo < x.mean() < hi
