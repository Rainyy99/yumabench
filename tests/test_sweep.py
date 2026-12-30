"""Breakpoint-sweep tests: determinism, known reference leaks, verdict
classification, and the tolerance parameter.

The reference-population anchors are the published leak numbers from the
plain report (seed 42, 40 epochs): under quality-only scoring the Sybil
split leaks +27.3 pp at 4 UIDs and copycats leak +19.8 pp at 20% stake;
the quality+novelty scorer collapses the Sybil leak below zero at 4 UIDs
while the copycat leak survives. Sweep grid points run with derived
seeds (base + grid index), so point values land near — not exactly on —
the single-seed report numbers; the assertions check the sweep's leaks
and verdicts are consistent with them.
"""

import subprocess
import sys
from pathlib import Path

import pytest

from subnet_stress.scoring import QualityNoveltyScoring, QualityOnlyScoring
from subnet_stress.sweep import (
    AXES,
    SweepPoint,
    classify,
    format_sweep_card,
    sweep_axis,
)

SYBIL, COPYCAT, SPAM, DELAYED, COLLUSION = AXES


def _point(result, value):
    return next(p for p in result.points if p.value == value)


def test_sweep_is_deterministic():
    a = sweep_axis(SYBIL, QualityOnlyScoring(), epochs=12, grid=(2.0, 4.0, 8.0))
    b = sweep_axis(SYBIL, QualityOnlyScoring(), epochs=12, grid=(2.0, 4.0, 8.0))
    assert [(p.value, p.seed, p.leak) for p in a.points] == [
        (p.value, p.seed, p.leak) for p in b.points
    ]
    assert a.verdict == b.verdict
    # Multi-seed: 3 seeds per point, derived from the base seed.
    assert [p.seeds for p in a.points] == [(42, 43, 44), (45, 46, 47), (48, 49, 50)]
    for p in a.points:
        assert p.leak == pytest.approx(sum(p.leaks) / 3)
        assert p.leak_spread == (min(p.leaks), max(p.leaks))


def test_naive_sybil_leaks_from_the_first_split():
    result = sweep_axis(SYBIL, QualityOnlyScoring(), epochs=40)
    # Known reference result: +27.3 pp to a 4-UID split.
    assert _point(result, 4.0).leak == pytest.approx(0.273, abs=0.02)
    # Even the weakest split (2 UIDs) is far beyond the 1 pp tolerance.
    assert result.verdict == "ALREADY LEAKING"
    assert result.resistant_up_to is None


def test_novelty_defense_holds_sybil_at_reference_scale_then_breaks():
    result = sweep_axis(SYBIL, QualityNoveltyScoring(), epochs=40)
    # Known reference result: at 4 UIDs the Sybil leak collapses below 0.
    assert _point(result, 4.0).leak < 0.0
    # The defense holds past the reference scale but is not absolute:
    # at larger splits the leak returns and crosses tolerance.
    assert result.verdict == "BREAKS AT"
    assert result.breakpoint_value > 4.0
    assert result.resistant_up_to == pytest.approx(result.breakpoint_value - 1.0)


def test_copycat_leak_survives_both_scorers():
    for scoring in (QualityOnlyScoring(), QualityNoveltyScoring()):
        result = sweep_axis(COPYCAT, scoring, epochs=40)
        # Known reference result: +19.8 pp of dividends at 20% stake,
        # under the naive scorer AND under the novelty defense (a
        # miner-side scoring fix cannot solve a validator-side leak).
        assert _point(result, 0.20).leak == pytest.approx(0.198, abs=0.02)
        # No dividends with no stake; the leak grows with stake share and
        # crosses tolerance well before the reference configuration.
        assert _point(result, 0.0).leak == 0.0
        assert result.verdict == "BREAKS AT"
        assert result.breakpoint_value <= 0.20


def test_novelty_defense_pushes_spam_breakpoint_to_stronger_attack():
    naive = sweep_axis(SPAM, QualityOnlyScoring(), epochs=40)
    defended = sweep_axis(SPAM, QualityNoveltyScoring(), epochs=40)
    assert naive.verdict == "BREAKS AT"
    assert defended.verdict == "BREAKS AT"
    # Lower cost ratio = stronger attack: the defended mechanism only
    # breaks at a strictly stronger (cheaper) spam configuration.
    assert defended.breakpoint_value < naive.breakpoint_value


def _pts(*leaks):
    return tuple(
        SweepPoint(value=float(i + 1), seed=42 + i, leak=leak)
        for i, leak in enumerate(leaks)
    )


def test_classify_all_three_verdicts():
    tol = 0.01
    kind, bp = classify(_pts(0.0, 0.005, -0.02), tol)
    assert (kind, bp) == ("RESISTANT UP TO", None)
    kind, bp = classify(_pts(0.0, 0.05, 0.2), tol)
    assert (kind, bp) == ("BREAKS AT", 2.0)
    kind, bp = classify(_pts(0.3, 0.4), tol)
    assert (kind, bp) == ("ALREADY LEAKING", 1.0)
    with pytest.raises(ValueError):
        classify((), tol)


def test_tolerance_changes_the_verdict():
    points = _pts(0.005, 0.03, 0.2)
    # Same leak curve, three tolerances, three verdicts: the tolerance is
    # the designer's stated loss budget, and the verdict follows it.
    assert classify(points, 0.5)[0] == "RESISTANT UP TO"
    assert classify(points, 0.01)[0] == "BREAKS AT"
    assert classify(points, 0.0)[0] == "ALREADY LEAKING"
    # And on a real sweep: a tolerance above every measured leak turns
    # the naive mechanism's Sybil verdict into RESISTANT UP TO the grid
    # maximum — the claim is always relative to the stated tolerance.
    result = sweep_axis(SYBIL, QualityOnlyScoring(), epochs=12, grid=(2.0, 4.0))
    assert classify(result.points, 1.0)[0] == "RESISTANT UP TO"
    assert classify(result.points, result.tolerance)[0] == "ALREADY LEAKING"


def test_verdict_card_is_bounded_and_reproducible():
    result = sweep_axis(SPAM, QualityOnlyScoring(), epochs=12)
    card = format_sweep_card(result)
    assert "VERDICT: BREAKS AT" in card
    assert "seed" in card and "tolerance" in card
    # Framing law: the card states a measured margin only — the word
    # "safe" (in any form) never appears as a claim.
    assert "safe" not in card.lower()


# ---------------------------------------------------------------------------
# Input validation (regressions for the audit's two robustness findings):
# nonsense values must fail cleanly, never traceback or silently mislead.
# ---------------------------------------------------------------------------


def test_spam_grid_rejects_nonpositive_cost_ratios():
    # 0.0 used to crash with ZeroDivisionError inside the builder; a
    # negative ratio used to complete with a meaningless verdict.
    with pytest.raises(ValueError, match="cost ratio"):
        sweep_axis(SPAM, QualityOnlyScoring(), epochs=2, grid=(0.0,))
    with pytest.raises(ValueError, match="cost ratio"):
        sweep_axis(SPAM, QualityOnlyScoring(), epochs=2, grid=(1.0, -0.5))


def test_other_axes_reject_nonsense_grid_values():
    with pytest.raises(ValueError, match="identity count"):
        sweep_axis(SYBIL, QualityOnlyScoring(), epochs=2, grid=(0.0,))
    with pytest.raises(ValueError, match="stake share"):
        sweep_axis(COPYCAT, QualityOnlyScoring(), epochs=2, grid=(1.5,))
    with pytest.raises(ValueError, match="stake share"):
        sweep_axis(COPYCAT, QualityOnlyScoring(), epochs=2, grid=(-0.1,))


def _run_cli(*args):
    root = Path(__file__).resolve().parent.parent
    return subprocess.run(
        [sys.executable, "-m", "subnet_stress", *args],
        capture_output=True,
        text=True,
        cwd=root,
    )


@pytest.mark.parametrize(
    "args",
    [
        ("sweep", "--epochs", "0"),
        ("sweep", "--seed", "-1"),
        ("sweep", "--tolerance", "-0.5"),
        ("sweep", "--seeds", "0"),
    ],
)
def test_cli_rejects_invalid_sweep_args_cleanly(args):
    proc = _run_cli(*args)
    assert proc.returncode != 0
    # One clean error line: no traceback, and no partial sweep output
    # before the failure.
    assert "Traceback" not in proc.stderr
    assert "invalid" in proc.stderr
    assert "Breakpoint sweep" not in proc.stdout


def test_delayed_copycat_and_collusion_axes_produce_cards():
    for axis in (DELAYED, COLLUSION):
        result = sweep_axis(axis, QualityNoveltyScoring(), epochs=20,
                            grid=axis.grid[:3], seeds_per_point=2)
        card = format_sweep_card(result)
        assert axis.attack in card and "VERDICT:" in card
        assert "spread" in card
    # Collusion boost 0 is the no-attack baseline for the ring label.
    base = sweep_axis(COLLUSION, QualityNoveltyScoring(), epochs=20,
                      grid=(0.0, 8.0), seeds_per_point=2)
    assert base.points[-1].leak > base.points[0].leak


def test_nonmonotonic_curve_is_noted_on_card():
    from subnet_stress.sweep import SweepResult
    pts = _pts(0.0, 0.05, 0.0)
    result = SweepResult(attack="Sybil split", axis="identity count",
                         unit="UIDs", scoring_name="x", tolerance=0.01,
                         base_seed=42, epochs=40, points=pts)
    assert "non-monotonic" in format_sweep_card(result)
