import numpy as np
import pytest

from softmax_temp import uncertainty as U

rng = np.random.default_rng(0)


def test_auroc_perfect_reversed_and_ties():
    assert U.auroc([3, 4, 5], [0, 1, 2]) == 1.0
    assert U.auroc([0, 1, 2], [3, 4, 5]) == 0.0
    assert U.auroc([1, 1], [1, 1]) == 0.5
    assert np.isnan(U.auroc([], [1.0]))


def test_auroc_matches_bruteforce():
    pos, neg = rng.normal(1, 1, 200), rng.normal(0, 1, 300)
    brute = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
    assert U.auroc(pos, neg) == pytest.approx(brute)


def test_aurc_perfect_ranking_equals_oracle_and_reverse_is_worse():
    correct = np.array([True] * 7 + [False] * 3)
    good = np.linspace(1, 0, 10)          # correct ones ranked first
    bad = good[::-1].copy()               # errors ranked first
    assert U.e_aurc(good, correct) == pytest.approx(0.0, abs=1e-12)
    assert U.e_aurc(bad, correct) > 0.1
    assert U.aurc(bad, correct) > U.aurc(good, correct)


def test_optimal_aurc_zero_when_all_correct_and_selective_accuracy():
    assert U.optimal_aurc(np.ones(10, dtype=bool)) == 0.0
    correct = np.array([True, True, False, True])
    scores = np.array([0.9, 0.8, 0.1, 0.7])
    assert U.selective_accuracy(scores, correct, 1.0) == pytest.approx(correct.mean())
    assert U.selective_accuracy(scores, correct, 0.75) == 1.0  # the error is the least confident


def test_log_msp_monotone_and_does_not_saturate():
    z = np.array([[1000.0, 0.0], [500.0, 0.0], [1.0, 0.0]])
    s = U.log_msp(z)
    assert s[1] < 0.0 and s[0] <= 0.0  # strictly negative at gap 500: not rounded to exactly 0
    assert s[2] < s[1]                 # and still ranks the less confident row lower
    p = np.exp(U.log_msp(np.array([[2.0, 0.0, -1.0]])))
    assert p[0] == pytest.approx(np.exp(2) / (np.exp(2) + 1 + np.exp(-1)))


def test_log_msp_handles_tied_maxima():
    assert U.log_msp(np.array([[1.0, 1.0]]))[0] == pytest.approx(np.log(0.5))


def test_fit_temperature_recovers_true_temperature():
    n, c, t_true = 30000, 10, 2.5
    z = rng.normal(0, 3, (n, c))
    p = np.exp(U.log_softmax(z, t_true))
    y = np.array([rng.choice(c, p=row) for row in p[:5000]])
    t_hat = U.fit_temperature(z[:5000], y)
    assert t_hat == pytest.approx(t_true, rel=0.15)


def test_nll_ece_basic():
    z = np.array([[10.0, 0.0], [10.0, 0.0]])
    assert U.nll(z, np.array([0, 0])) < 1e-3
    assert U.ece(z, np.array([0, 1])) == pytest.approx(0.5, abs=1e-3)  # conf ~1, accuracy 0.5


def test_energy_score_orders_by_logit_magnitude():
    assert U.energy_score(np.array([[5.0, 0.0]]))[0] > U.energy_score(np.array([[1.0, 0.0]]))[0]
