"""Hand-computed verification package (38 checks, locked two-sided)."""
import numpy as np
import pytest

from subnet_stress.case_studies.sn50_synth import (
    RollingLeaderboard, crps_ensemble, run_case_study,
    softmax_allocations, transform_scores,
)

def test_case_a_honest():
    L = transform_scores([10, 12, 14, 16, 20])
    assert L.tolist() == [0, 2, 4, 6, 10]
    assert softmax_allocations(L)[0] == pytest.approx(0.342544, abs=1e-6)

def test_case_b_outlier_cap_10x_median():
    L = transform_scores([10, 12, 14, 16, 1000])
    assert L[-1] == 130  # median 14, cap 140, minus best 10

def test_case_b2_no_p90_cap_anti_readme():
    L = transform_scores([10, 12, 14, 16, 30])
    assert L[-1] == 20  # stale README p90 cap would give 13.2

def test_case_c_missed_p95_floor():
    L = transform_scores([10, 12, 14, 16, 20, None])
    assert L[-1] == pytest.approx(9.2)  # p95 19.2 minus best 10
    alloc = softmax_allocations(L)
    assert alloc[-1] == pytest.approx(0.079340, abs=1e-6)
    assert alloc[-1] > alloc[4]  # missed beats worst honest (L=10)

def test_case_d_duplicate_mass():
    L = transform_scores([10, 10, 10, 14])
    assert L.tolist() == [0, 0, 0, 4]
    assert softmax_allocations(L)[:3].sum() == pytest.approx(0.845353, abs=1e-6)

def test_case_e_duplicates_control_median_and_p95():
    base = [10, 20, 30, 40]
    assert np.median(base) == 25
    dup_best = transform_scores(base + [10, 10, 10])
    # median shifts 25 -> 10, cap 250 -> 100 (2.5x tightening)
    assert dup_best.max() == 30
    dup_worst = transform_scores(base + [40, 40, 40, None])
    assert dup_worst[-1] == dup_worst.max()  # missed == worst honest

def test_crps_known_values():
    assert crps_ensemble([5.0], 5.0) == 0.0
    assert crps_ensemble([0.0, 10.0], 0.0) == pytest.approx(2.5)
    assert crps_ensemble([10.0, 10.0, 10.0], 4.0) == pytest.approx(6.0)

def test_softmax_sums_to_one_and_sign():
    alloc = softmax_allocations([0, 2, 4, 6, 10])
    assert alloc.sum() == pytest.approx(1.0)
    assert alloc[0] > alloc[-1]  # lower loss wins; wrong sign flips this

def test_rolling_window_discards_old():
    board = RollingLeaderboard(window=2, warmup=1)
    board.update([10, 20])
    board.update([10, 20])
    board.update([20, 10])
    assert board.rolling_scores().tolist() == [5.0, 5.0]
    assert board.ready

def test_case_study_sybil_curve_grows():
    result = run_case_study(seed=42)
    shares = [s for _, s in result.sybil_curve]
    assert shares == sorted(shares)
    assert shares[-1] > 3 * shares[0]
    assert result.missed_floor > 0
