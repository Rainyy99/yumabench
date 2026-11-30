"""End-to-end scenario tests: determinism and attack-leak detection."""

import numpy as np
import pytest

from subnet_stress.scoring import QualityNoveltyScoring, QualityOnlyScoring
from subnet_stress.sim import default_scenario, run_scenario


def _row(summary, strategy):
    return next(r for r in summary if r["strategy"] == strategy)


def test_determinism_same_seed_same_result():
    a = run_scenario(default_scenario(epochs=10, seed=123))
    b = run_scenario(default_scenario(epochs=10, seed=123))
    np.testing.assert_array_equal(a.incentive_history, b.incentive_history)
    np.testing.assert_array_equal(a.dividends_history, b.dividends_history)
    np.testing.assert_array_equal(a.miner_emission_by_agent, b.miner_emission_by_agent)
    np.testing.assert_array_equal(a.quality_by_agent, b.quality_by_agent)


def test_different_seed_different_result():
    a = run_scenario(default_scenario(epochs=10, seed=1))
    b = run_scenario(default_scenario(epochs=10, seed=2))
    assert not np.array_equal(a.incentive_history, b.incentive_history)


def test_naive_mechanism_leaks_to_sybil_and_copycat():
    """Under quality-only scoring, duplicated work is paid at face value:
    the Sybil split must capture more emission than its share of unique
    quality work, and the copycat validators must earn dividends while
    doing zero evaluation work."""
    result = run_scenario(default_scenario(scoring=QualityOnlyScoring(), epochs=40))
    sybil = _row(result.miner_summary(), "sybil")
    assert sybil["leak"] > 0.02, sybil
    copycat = _row(result.validator_summary(), "copycat-validator")
    assert copycat["work_share"] == 0.0
    assert copycat["dividend_share"] > 0.05, copycat
    assert copycat["leak"] > 0.02, copycat


def test_novelty_penalty_shrinks_sybil_leak():
    """The reference defended mechanism must leak strictly less to the
    Sybil split than the naive mechanism on the identical population."""
    naive = run_scenario(default_scenario(scoring=QualityOnlyScoring(), epochs=40))
    defended = run_scenario(default_scenario(scoring=QualityNoveltyScoring(), epochs=40))
    naive_leak = _row(naive.miner_summary(), "sybil")["leak"]
    defended_leak = _row(defended.miner_summary(), "sybil")["leak"]
    assert defended_leak < naive_leak
    assert defended_leak < 0.02, defended_leak


def test_emission_totals_are_conserved():
    result = run_scenario(default_scenario(epochs=15))
    per_epoch_miner_total = 0.41
    assert result.miner_emission_by_agent.sum() == pytest.approx(
        per_epoch_miner_total * 15, rel=1e-9
    )
    assert result.validator_emission_by_agent.sum() == pytest.approx(
        per_epoch_miner_total * 15, rel=1e-9
    )
