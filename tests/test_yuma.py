"""Property tests for the Yuma consensus core.

Each test pins down a documented property of the spec (see yuma.py):
stake-weighted median consensus, kappa clipping, normalized incentives
and dividends, the 41/41/18 emission split, and EMA bond convergence.
"""

import numpy as np
import pytest

from subnet_stress.yuma import YumaParams, consensus_weights, yuma_epoch


def brute_force_consensus(W, S, kappa):
    """Reference implementation straight from the spec's argmax formula:
    Wbar_j = max{ w : sum_i S_i * [W_ij >= w] >= kappa } over candidate w."""
    S = S / S.sum()
    out = np.zeros(W.shape[1])
    for j in range(W.shape[1]):
        candidates = np.unique(W[:, j])
        supported = [w for w in candidates if S[W[:, j] >= w].sum() >= kappa]
        out[j] = max(supported) if supported else 0.0
    return out


def test_consensus_matches_spec_formula():
    rng = np.random.default_rng(7)
    for kappa in (0.3, 0.5, 0.7):
        W = rng.random((6, 9))
        W = W / W.sum(axis=1, keepdims=True)
        S = rng.random(6) + 0.1
        np.testing.assert_allclose(
            consensus_weights(W, S / S.sum(), kappa),
            brute_force_consensus(W, S, kappa),
            atol=1e-12,
        )


def test_clipping_never_exceeds_consensus_or_original():
    rng = np.random.default_rng(3)
    W = rng.random((5, 8))
    S = rng.random(5) + 0.1
    r = yuma_epoch(W, S)
    assert np.all(r.clipped_weights <= r.consensus + 1e-12)
    normalized = W / W.sum(axis=1, keepdims=True)
    assert np.all(r.clipped_weights <= normalized + 1e-12)


def test_incentive_dividends_and_emissions_normalize():
    rng = np.random.default_rng(11)
    W = rng.random((4, 7)) + 0.05
    S = rng.random(4) + 0.1
    r = yuma_epoch(W, S, total_emission=2.0)
    assert r.incentive.sum() == pytest.approx(1.0)
    assert r.dividends.sum() == pytest.approx(1.0)
    total = r.miner_emission.sum() + r.validator_emission.sum() + r.owner_emission
    assert total == pytest.approx(2.0)
    # The documented 41 / 41 / 18 split.
    assert r.miner_emission.sum() == pytest.approx(0.41 * 2.0)
    assert r.validator_emission.sum() == pytest.approx(0.41 * 2.0)
    assert r.owner_emission == pytest.approx(0.18 * 2.0)


def test_kappa_clipping_defeats_minority_cabal():
    # Honest validator holds 80% of stake and rates miner 0 low (0.1);
    # a 20% cabal validator maxes miner 0 out (1.0). Consensus for miner 0
    # must be the majority-supported 0.1, and the cabal weight is clipped.
    W = np.array([[0.1, 0.9], [1.0, 0.0]])
    S = np.array([0.8, 0.2])
    r = yuma_epoch(W, S, YumaParams(kappa=0.5))
    assert r.consensus[0] == pytest.approx(0.1)
    assert r.clipped_weights[1, 0] == pytest.approx(0.1)


def test_majority_supported_weight_survives_clipping():
    # A weight backed by >= kappa of stake is consensus, not clipped.
    W = np.array([[0.9, 0.1], [0.1, 0.9]])
    S = np.array([0.6, 0.4])
    r = yuma_epoch(W, S, YumaParams(kappa=0.5))
    assert r.consensus[0] == pytest.approx(0.9)
    assert r.clipped_weights[0, 0] == pytest.approx(0.9)


def test_single_validator_incentive_equals_its_weights():
    W = np.array([[0.2, 0.3, 0.5]])
    S = np.array([1.0])
    r = yuma_epoch(W, S)
    np.testing.assert_allclose(r.incentive, [0.2, 0.3, 0.5], atol=1e-12)


def test_bonds_ema_converges_to_instant_bonds():
    rng = np.random.default_rng(5)
    W = rng.random((4, 6)) + 0.05
    S = rng.random(4) + 0.1
    bonds = None
    prev_dividends = None
    for _ in range(300):
        r = yuma_epoch(W, S, bonds_prev=bonds)
        bonds = r.bonds
        prev_dividends = r.dividends
    # With constant weights, EMA bonds converge to the instant bonds and
    # dividends stop moving.
    np.testing.assert_allclose(bonds, r.instant_bonds, atol=1e-6)
    r2 = yuma_epoch(W, S, bonds_prev=bonds)
    np.testing.assert_allclose(r2.dividends, prev_dividends, atol=1e-9)


def test_yuma_epoch_is_pure_and_deterministic():
    rng = np.random.default_rng(9)
    W = rng.random((3, 5)) + 0.05
    S = rng.random(3) + 0.1
    a = yuma_epoch(W, S)
    b = yuma_epoch(W, S)
    np.testing.assert_array_equal(a.incentive, b.incentive)
    np.testing.assert_array_equal(a.bonds, b.bonds)
    np.testing.assert_array_equal(a.dividends, b.dividends)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        yuma_epoch(np.array([[0.5, -0.1]]), np.array([1.0]))
    with pytest.raises(ValueError):
        yuma_epoch(np.array([[0.5, 0.5]]), np.array([0.0]))
    with pytest.raises(ValueError):
        yuma_epoch(np.array([[0.5, 0.5]]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        YumaParams(kappa=1.5)
