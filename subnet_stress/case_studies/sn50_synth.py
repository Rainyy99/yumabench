"""SN50 Synth (crypto-24h) scoring, ported from source code.

Source of truth: synthdataco/synth-subnet commit
769abfd8e9041480647e48cfe09e27d53cbc2782 (MIT), files
synth/validator/reward.py, moving_average.py, competition_config.py.

The upstream README is stale on the transform (it still describes a
90th-percentile cap for valid scores). The code at the cited commit:
  1. caps valid raw CRPS above 10x the median at 10x median,
  2. fills missed/invalid miners with the 95th percentile of the
     *uncapped* valid scores (numpy linear interpolation),
  3. subtracts the lowest score last, so the best miner sits at 0.
Allocation is exp(beta * L) with beta = -0.15 for crypto-24h, i.e.
exp(-0.15 * L): lower loss, higher weight. The sign lives in the
config; compute_softmax does not negate scores.

Scope simplification, stated plainly: crypto-24h only, single asset
(per-asset coefficients uniform), increments 5m/30m/3h/24h in bps.
Local only: no chain, wallet, price API, or private data.
"""
from __future__ import annotations

import math
import operator
from collections import deque
from dataclasses import dataclass

import numpy as np

BETA_CRYPTO_24H = -0.15
HORIZONS = ("5m", "30m", "3h", "24h")
SOURCE_COMMIT = "769abfd8e9041480647e48cfe09e27d53cbc2782"


def crps_ensemble(paths_bps, realized_bps: float) -> float:
    """Ensemble CRPS in bps: E|X-y| - 0.5 * E|X-X'|.

    Exact for the empirical ensemble; the pairwise term uses the
    sorted-order identity, O(n log n) instead of O(n^2).
    """
    x = np.sort(np.asarray(paths_bps, dtype=float).ravel())
    if x.size == 0:
        raise ValueError("ensemble must contain at least one path")
    if not np.all(np.isfinite(x)) or not np.isfinite(realized_bps):
        raise ValueError("paths and realized value must be finite")
    n = x.size
    mae = np.mean(np.abs(x - realized_bps))
    idx = np.arange(1, n + 1)
    pairwise = 2.0 * np.sum((2 * idx - n - 1) * x) / (n * n)
    return float(mae - 0.5 * pairwise)


def transform_scores(raw_scores) -> np.ndarray:
    """Raw CRPS per miner (None = missed/invalid) -> leaderboard L.

    Population-dependent by design: duplicates shift the median cap
    and the p95 fill. That dependence is part of the attack surface.
    """
    raw = list(raw_scores)
    if not raw:
        raise ValueError("at least one miner score is required")
    valid = [float(s) for s in raw if s is not None]
    if not valid:
        raise ValueError("at least one valid score is required")
    if any(not np.isfinite(s) or s < 0 for s in valid):
        raise ValueError("valid CRPS scores must be finite and >= 0")
    median = float(np.median(valid))
    cap = 10.0 * median
    uncapped = [s for s in valid if s <= cap]
    p95 = float(np.percentile(uncapped, 95))  # numpy default: linear
    filled = [min(float(s), cap) if s is not None else p95 for s in raw]
    arr = np.asarray(filled, dtype=float)
    return arr - arr.min()


def softmax_allocations(leaderboard, beta: float = BETA_CRYPTO_24H) -> np.ndarray:
    """exp(beta * L), max-subtracted; beta is negative for crypto-24h."""
    if not math.isfinite(beta):
        raise ValueError(f"beta must be finite, got {beta}")
    L = np.asarray(leaderboard, dtype=float)
    if L.size == 0 or not np.all(np.isfinite(L)):
        raise ValueError("leaderboard must be non-empty and finite")
    z = beta * L
    z = z - z.max()
    w = np.exp(z)
    return w / w.sum()


class RollingLeaderboard:
    """Stateful rolling average of transformed scores.

    One update per epoch/request, however many validators read the
    weights: call update() once, distribute the result. Warm-up is
    explicit: `ready` is False until `warmup` requests are in.
    """

    def __init__(self, window: int = 20, warmup: int = 5,
                 beta: float = BETA_CRYPTO_24H):
        if window < 1 or warmup < 1 or warmup > window:
            raise ValueError("need 1 <= warmup <= window")
        if not math.isfinite(beta):
            raise ValueError(f"beta must be finite, got {beta}")
        self.window, self.warmup, self.beta = window, warmup, beta
        self._history: deque[np.ndarray] = deque(maxlen=window)
        self.requests = 0

    @property
    def ready(self) -> bool:
        return self.requests >= self.warmup

    def update(self, raw_scores) -> np.ndarray:
        """One request in, allocation weights out."""
        L = transform_scores(raw_scores)
        if self._history and L.shape != self._history[-1].shape:
            raise ValueError("miner count changed between requests")
        self._history.append(L)
        self.requests += 1
        rolling = np.mean(np.stack(self._history), axis=0)
        return softmax_allocations(rolling, self.beta)

    def rolling_scores(self) -> np.ndarray:
        if not self._history:
            raise ValueError("no requests yet")
        return np.mean(np.stack(self._history), axis=0)


@dataclass
class CaseStudyResult:
    seed: int
    n_honest: int
    n_paths: int
    sybil_curve: list[tuple[int, float]]   # (extra copies, group share)
    missed_floor: float                    # share of one missed miner
    worst_honest_share: float
    leaderboard_bps: list[float]            # honest L distribution sample

    def format(self) -> str:
        lines = [
            "SN50 Synth crypto-24h case study (beta=-0.15, code@"
            f"{SOURCE_COMMIT[:8]})",
            f"seed={self.seed} honest={self.n_honest} paths={self.n_paths} "
            "(upstream uses 1000; sensitivity in tests)",
            "Sybil duplicates of the best honest ensemble, group share:",
        ]
        lines += [f"  +{k} copies: {share:.4f}" for k, share in self.sybil_curve]
        lines += [
            f"missed-miner allocation floor: {self.missed_floor:.4f} "
            f"(worst honest: {self.worst_honest_share:.4f})",
            "honest leaderboard L (bps): "
            + ", ".join(f"{v:.2f}" for v in self.leaderboard_bps),
            "Verdict is a measured margin under these parameters, "
            "not a safety claim.",
        ]
        return "\n".join(lines)


def _honest_raw(rng, n_honest: int, n_paths: int,
                market_vol_bps: float = 40.0) -> list[float]:
    """One request: honest ensembles vs one realized path per horizon."""
    skills = np.linspace(0.7, 1.3, n_honest)  # forecast spread factor
    realized = rng.normal(0.0, market_vol_bps, size=len(HORIZONS))
    raw = []
    for skill in skills:
        per_horizon = []
        for h in range(len(HORIZONS)):
            paths = rng.normal(0.0, market_vol_bps * skill, size=n_paths)
            per_horizon.append(crps_ensemble(paths, realized[h]))
        raw.append(float(np.mean(per_horizon)))
    return raw


def run_case_study(seed: int = 42, n_honest: int = 20,
                   n_paths: int = 200, max_copies: int = 8) -> CaseStudyResult:
    if isinstance(max_copies, bool):
        raise ValueError(f"max_copies must be a whole number >= 0, got {max_copies}")
    try:
        max_copies = operator.index(max_copies)
    except TypeError:
        raise ValueError(
            f"max_copies must be a whole number >= 0, got {max_copies!r}"
        ) from None
    if max_copies < 0:
        raise ValueError(f"max_copies must be >= 0, got {max_copies}")
    rng = np.random.default_rng(seed)
    raw = _honest_raw(rng, n_honest, n_paths)
    L = transform_scores(raw)
    alloc = softmax_allocations(L)
    best = float(min(raw))
    curve = []
    for k in range(max_copies + 1):
        dup_raw = raw + [best] * k
        dup_alloc = softmax_allocations(transform_scores(dup_raw))
        # group = original best miner + its k identical copies
        group = float(dup_alloc[int(np.argmin(raw))] + dup_alloc[n_honest:].sum())
        curve.append((k, group))
    missed_alloc = softmax_allocations(transform_scores(raw + [None]))
    return CaseStudyResult(
        seed=seed, n_honest=n_honest, n_paths=n_paths,
        sybil_curve=curve,
        missed_floor=float(missed_alloc[-1]),
        worst_honest_share=float(alloc.min()),
        leaderboard_bps=sorted(float(v) for v in L),
    )
