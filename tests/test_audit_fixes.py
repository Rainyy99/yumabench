"""Regression tests for the 2026-12-31 audit fixes.

Each test pins one bug: re-running a Scenario object, attack labels in
the report, NaN/inf validation, the spam quality_mean parameter, CLI
diff validation, duplicate sweep grids, ring-member dedupe, and the
ring-members leak zero-total guard.
"""

import math

import numpy as np
import pytest

from subnet_stress.__main__ import main
from subnet_stress.case_studies.sn50_synth import (
    RollingLeaderboard,
    run_case_study,
    softmax_allocations,
)
from subnet_stress.report import ATTACK_LABELS, format_report
from subnet_stress.scoring import QualityNoveltyScoring, QualityOnlyScoring
from subnet_stress.sim import (
    MinerAgent,
    Scenario,
    ValidatorAgent,
    default_scenario,
    run_scenario,
)
from subnet_stress.strategies import (
    CollusionRingValidator,
    DelayedCopycatValidator,
    HonestMiner,
    HonestValidator,
    LowQualitySpamMiner,
)
from subnet_stress.sweep import AXES, SweepPoint, SweepResult, classify, sweep_axis
from subnet_stress.yuma import yuma_epoch

NAN = float("nan")
INF = float("inf")


def test_rerunning_same_scenario_object_is_bit_identical():
    scenario = default_scenario(epochs=10, seed=7)
    first = run_scenario(scenario)
    second = run_scenario(scenario)
    np.testing.assert_array_equal(first.incentive_history, second.incentive_history)
    np.testing.assert_array_equal(first.dividends_history, second.dividends_history)
    np.testing.assert_array_equal(
        first.miner_emission_by_agent, second.miner_emission_by_agent
    )
    np.testing.assert_array_equal(first.quality_by_agent, second.quality_by_agent)


def test_rerun_with_delayed_copycat_is_bit_identical():
    scoring = QualityNoveltyScoring()
    scenario = Scenario(
        miners=[MinerAgent(HonestMiner()) for _ in range(3)],
        validators=[
            ValidatorAgent(HonestValidator(scoring), stake=0.8),
            ValidatorAgent(DelayedCopycatValidator(delay=2), stake=0.2),
        ],
        epochs=8,
        seed=3,
    )
    first = run_scenario(scenario)
    second = run_scenario(scenario)
    np.testing.assert_array_equal(first.dividends_history, second.dividends_history)


def test_attack_labels_cover_new_attacks():
    assert {"delayed-copycat", "collusion-ring"} <= ATTACK_LABELS


def test_report_flags_delayed_copycat_leak():
    scoring = QualityNoveltyScoring()
    scenario = Scenario(
        miners=[MinerAgent(HonestMiner()) for _ in range(4)],
        validators=[
            ValidatorAgent(HonestValidator(scoring), stake=0.5),
            ValidatorAgent(DelayedCopycatValidator(delay=1), stake=0.5),
        ],
        epochs=20,
        seed=42,
    )
    report = format_report(run_scenario(scenario), "t")
    row = next(l for l in report.splitlines() if l.startswith("delayed-copycat"))
    # Whatever the leak sign, the label must be treated as an attack,
    # never as a baseline "above work share".
    assert "above work share" not in row


@pytest.mark.parametrize("bad", [NAN, INF, -INF])
def test_classify_rejects_nonfinite_tolerance(bad):
    points = (SweepPoint(value=1.0, seed=0, leak=0.0),)
    with pytest.raises(ValueError):
        classify(points, bad)


def test_classify_rejects_nan_leak():
    points = (SweepPoint(value=1.0, seed=0, leak=NAN),)
    with pytest.raises(ValueError):
        classify(points, 0.01)


def test_duplicate_grid_values_resistant_up_to_by_index():
    result = SweepResult(
        attack="Sybil split",
        axis="identity count",
        unit="UIDs",
        scoring_name="x",
        tolerance=0.01,
        base_seed=0,
        epochs=1,
        points=(
            SweepPoint(value=2.0, seed=0, leak=0.0),
            SweepPoint(value=2.0, seed=0, leak=0.5),
            SweepPoint(value=3.0, seed=0, leak=0.6),
        ),
    )
    assert result.verdict == "BREAKS AT"
    assert result.breakpoint_value == 2.0
    assert result.resistant_up_to == 2.0  # first point, not wrapped to last


@pytest.mark.parametrize("bad", [NAN, INF])
def test_yuma_rejects_nonfinite_bonds_and_emission(bad):
    W = np.array([[0.5, 0.5]])
    S = np.array([1.0])
    with pytest.raises(ValueError):
        yuma_epoch(W, S, bonds_prev=np.array([[bad, 0.0]]))
    with pytest.raises(ValueError):
        yuma_epoch(W, S, total_emission=bad)


def test_yuma_rejects_negative_emission():
    with pytest.raises(ValueError):
        yuma_epoch(np.array([[1.0]]), np.array([1.0]), total_emission=-1.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"task_dim": 0},
        {"observation_noise": NAN},
        {"observation_noise": -0.1},
    ],
)
def test_scenario_rejects_bad_params(kwargs):
    with pytest.raises(ValueError):
        Scenario(
            miners=[MinerAgent(HonestMiner())],
            validators=[ValidatorAgent(DelayedCopycatValidator(), stake=1.0)],
            **kwargs,
        )


@pytest.mark.parametrize("bad_stake", [NAN, INF])
def test_scenario_rejects_nonfinite_stake(bad_stake):
    with pytest.raises(ValueError):
        Scenario(
            miners=[MinerAgent(HonestMiner())],
            validators=[ValidatorAgent(DelayedCopycatValidator(), stake=bad_stake)],
        )


def test_spam_quality_mean_is_used():
    rng = np.random.default_rng(0)
    task = np.ones(4) / 2
    low = LowQualitySpamMiner(quality_mean=0.05)
    high = LowQualitySpamMiner(quality_mean=0.9)
    low_q = [low.respond(task, rng, e).quality for e in range(20)]
    high_q = [high.respond(task, rng, e).quality for e in range(20)]
    assert max(low_q) <= 0.15
    assert min(high_q) >= 0.8


@pytest.mark.parametrize("bad", [NAN, INF, -0.1, 1.1])
def test_spam_quality_mean_validated(bad):
    with pytest.raises(ValueError):
        LowQualitySpamMiner(quality_mean=bad)


def test_ring_member_duplicates_do_not_double_boost():
    scoring = QualityNoveltyScoring()
    ring = CollusionRingValidator(scoring, (0, 0, 1, 1), boost=2.0)
    assert ring.member_indices == (0, 1)
    with pytest.raises(ValueError):
        CollusionRingValidator(scoring, (0,), boost=NAN)


def test_ring_members_leak_zero_totals_not_nan():
    from subnet_stress.sweep import _leak_of

    class FakeResult:
        miner_emission_by_agent = np.zeros(4)
        quality_by_agent = np.zeros(4)

    leak = _leak_of(FakeResult(), "miner", "ring-members")
    assert leak == 0.0
    assert math.isfinite(leak)


def test_cli_diff_rejects_bad_seed(monkeypatch):
    monkeypatch.setattr("sys.argv", ["subnet_stress", "diff", "--seed", "abc"])
    with pytest.raises(SystemExit, match="invalid value"):
        main()


def test_cli_diff_rejects_negative_seed(monkeypatch):
    monkeypatch.setattr("sys.argv", ["subnet_stress", "diff", "--seed", "-1"])
    with pytest.raises(SystemExit, match="invalid --seed"):
        main()


def test_cli_sweep_rejects_nan_tolerance(monkeypatch):
    monkeypatch.setattr(
        "sys.argv", ["subnet_stress", "sweep", "--tolerance", "nan"]
    )
    with pytest.raises(SystemExit, match="invalid --tolerance"):
        main()


@pytest.mark.parametrize("bad_beta", [NAN, INF, -INF])
def test_sn50_beta_must_be_finite(bad_beta):
    with pytest.raises(ValueError, match="beta must be finite"):
        softmax_allocations([0.0, 1.0], beta=bad_beta)
    with pytest.raises(ValueError, match="beta must be finite"):
        RollingLeaderboard(beta=bad_beta)


def test_sweep_rejects_reversed_grid():
    sybil = next(a for a in AXES if a.attack == "Sybil split")
    with pytest.raises(ValueError, match="strictly increasing"):
        sweep_axis(sybil, QualityOnlyScoring(), epochs=1, grid=(8.0, 2.0))


def test_sweep_rejects_reversed_spam_grid():
    # Spam runs weakest -> strongest as cost ratio falls, so an
    # increasing custom grid is the reversed one on this axis.
    spam = next(a for a in AXES if a.attack == "Low-quality spam")
    with pytest.raises(ValueError, match="strictly decreasing"):
        sweep_axis(spam, QualityOnlyScoring(), epochs=1, grid=(0.05, 1.0))


def test_sn50_max_copies_must_not_be_negative():
    with pytest.raises(ValueError, match="max_copies must be >= 0"):
        run_case_study(max_copies=-1)


@pytest.mark.parametrize("bad_index", [1.9, NAN])
def test_ring_member_float_index_not_truncated(bad_index):
    with pytest.raises(ValueError, match="must be an integer"):
        CollusionRingValidator(QualityOnlyScoring(), [bad_index])
