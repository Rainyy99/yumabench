import numpy as np
import pytest

from subnet_stress import (
    CollusionRingValidator, DelayedCopycatValidator, QualityNoveltyScoring,
    QualityOnlyScoring, default_scenario, diff_results, run_scenario,
)
from subnet_stress.sim import MinerAgent, Scenario, ValidatorAgent
from subnet_stress.strategies import HonestMiner, ValidatorContext


def _ctx(quality, last=None):
    return ValidatorContext(responses=[None] * len(quality),
                            observed_quality=np.asarray(quality, float),
                            last_incentive=last)


def test_collusion_ring_boosts_members_only():
    v = CollusionRingValidator(QualityOnlyScoring(), [1, 3], boost=2.0)
    w = v.weights(_ctx([0.5, 0.5, 0.5, 0.5]))
    assert w.tolist() == [0.5, 1.5, 0.5, 1.5]


def test_collusion_ring_validates():
    with pytest.raises(ValueError):
        CollusionRingValidator(QualityOnlyScoring(), [], boost=1.0)
    v = CollusionRingValidator(QualityOnlyScoring(), [9])
    with pytest.raises(ValueError):
        v.weights(_ctx([0.5, 0.5]))


def test_delayed_copycat_lags():
    v = DelayedCopycatValidator(delay=2)
    assert v.weights(_ctx([0, 0], None)).tolist() == [0.5, 0.5]
    v.weights(_ctx([0, 0], np.array([1.0, 0.0])))
    w = v.weights(_ctx([0, 0], np.array([0.0, 1.0])))
    assert w.tolist() == [1.0, 0.0]  # two epochs back, not the latest


def test_delayed_copycat_validates_delay():
    with pytest.raises(ValueError):
        DelayedCopycatValidator(delay=0)


def test_collusion_ring_earns_more_for_members_in_sim():
    miners = [MinerAgent(HonestMiner(skill=0.85)) for _ in range(6)]
    ring = [ValidatorAgent(
        CollusionRingValidator(QualityOnlyScoring(), [0, 1], boost=3.0),
        stake=1.0)]
    result = run_scenario(Scenario(miners=miners, validators=ring,
                                   epochs=20, seed=42))
    shares = result.miner_emission_by_agent / result.miner_emission_by_agent.sum()
    assert shares[0] + shares[1] > 2 / 6  # above equal share


def test_regression_diff_sybil_leak_collapses():
    before = run_scenario(default_scenario(scoring=QualityOnlyScoring()))
    after = run_scenario(default_scenario(scoring=QualityNoveltyScoring()))
    rows = {r.strategy: r for r in diff_results(before, after)}
    assert rows["sybil"].leak_before > 0.2
    assert rows["sybil"].leak_delta < -0.2


def test_regression_diff_deterministic():
    a = run_scenario(default_scenario(scoring=QualityOnlyScoring()))
    b = run_scenario(default_scenario(scoring=QualityOnlyScoring()))
    assert all(r.emission_delta == 0 for r in diff_results(a, b))
