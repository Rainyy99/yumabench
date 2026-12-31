"""Breakpoint sweep — the security verdict.

The leak report (``report.py``) answers *does this attack pay, at this one
strength?* The sweep answers the designer's real question: *how much
attack pressure does the mechanism withstand before it starts paying?*

For each attack in the library, the sweep varies attacker strength across
a deterministic grid — Sybil identity count, copycat stake share, spam
cost ratio — runs the full simulation at every grid point, and measures
the same leak the report uses (emission share minus unique-work share,
see ``sim.py``). The first grid point whose leak exceeds the tolerance is
the **breakpoint**. The verdict card then states a bounded, reproducible
claim, in exactly one of three forms:

* ``RESISTANT UP TO <max>`` — leak stayed within tolerance at every grid
  point, up to the strongest attack tested.
* ``BREAKS AT <x>`` — leak first exceeded tolerance at ``x``; the
  mechanism held up to the previous grid point.
* ``ALREADY LEAKING`` — leak exceeds tolerance at the weakest grid point;
  there is no tested strength at which the mechanism holds.

That boundedness is the point of the tool. A verdict covers only the
tested attack, over the tested grid, under the printed seed and
parameters — it is a measured margin, never a blanket assurance, and the
cards say so on their face.

Grids are ordered weakest -> strongest attack. Each grid point runs
over several seeds (``seeds_per_point``, default 3) derived
deterministically from the base seed, and reports the mean leak with
its min-max spread, so a breakpoint is not one seed's noise. A sweep
re-run with the same arguments is bit-identical and any single run
can be reproduced alone from its printed seed.

The spam axis needs one modeling note. ``LowQualitySpamMiner`` charges a
fixed cost per response and the leak metric does not read cost, so a
"cost ratio" is expressed the way it bites in practice: the attacker has
a fixed per-epoch budget (here: what 2 honest miners spend, 2.0 cost
units) and a cheaper unit cost buys more spam identities.
``cost_ratio`` is spam cost per response relative to an honest response
(1.0); the identity count at each grid point is
``round(budget / cost_ratio)``. Lower ratio = stronger attack.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

from .report import FLAG_THRESHOLD
from .scoring import ScoringFunction
from .sim import MinerAgent, Scenario, ValidatorAgent, run_scenario
from .strategies import (
    CollusionRingValidator,
    CopycatValidator,
    DelayedCopycatValidator,
    HonestMiner,
    HonestValidator,
    LowQualitySpamMiner,
    Response,
    SybilOperator,
    SybilSplitMiner,
)

#: Default leak tolerance, as a fraction of the emission pool. Identical
#: to report.py's flag threshold: a strategy leaking more than this is
#: flagged as profiting there, and breaks the mechanism here.
DEFAULT_TOLERANCE = FLAG_THRESHOLD

_HONEST_SKILLS = (0.95, 0.9, 0.85, 0.85, 0.8, 0.75)
_HONEST_STAKES = (0.25, 0.20, 0.20, 0.15)  # sums to 0.80
_COPYCAT_STAKES = (0.12, 0.08)  # sums to 0.20
_REFERENCE_COPYCAT_SHARE = 0.20
_REFERENCE_SYBIL_SPLITS = 4
_SPAM_BUDGET = 2.0  # per-epoch cost units: what 2 honest miners spend


# ---------------------------------------------------------------------------
# Population builders (fresh strategy instances per scenario: strategies
# hold per-run state, so nothing is shared between grid points)
# ---------------------------------------------------------------------------


def _honest_miners() -> list[MinerAgent]:
    return [MinerAgent(HonestMiner(skill=s)) for s in _HONEST_SKILLS]


def _sybil_miners(n_splits: int) -> list[MinerAgent]:
    operator = SybilOperator(n_splits=n_splits, skill=0.7)
    return [MinerAgent(SybilSplitMiner(operator)) for _ in range(n_splits)]


def _validators(scoring, attacker_share, make_attacker=None):
    """Honest validators plus an attacker bloc holding attacker_share.

    make_attacker() builds one fresh attacker strategy per validator
    (strategies hold per-run state). Default: plain copycats.
    """
    if make_attacker is None:
        make_attacker = CopycatValidator
    honest_total = sum(_HONEST_STAKES)
    attacker_total = sum(_COPYCAT_STAKES)
    validators = [
        ValidatorAgent(HonestValidator(scoring), stake=s / honest_total * (1.0 - attacker_share))
        for s in _HONEST_STAKES
    ]
    validators += [
        ValidatorAgent(make_attacker(), stake=s / attacker_total * attacker_share)
        for s in _COPYCAT_STAKES
    ]
    return validators


class _CostedSpamMiner(LowQualitySpamMiner):
    """Spam whose per-response cost is set by the sweep's cost ratio.

    Behavior (template, quality distribution) is exactly the library
    strategy's; only the charged cost differs, so the fixed-budget
    identity count — not the response — is what the axis really varies.
    """

    def __init__(self, cost_ratio: float):
        super().__init__()
        self.cost_ratio = cost_ratio

    def respond(self, task, rng, epoch):
        r = super().respond(task, rng, epoch)
        return Response(vector=r.vector, quality=r.quality, cost=self.cost_ratio)


# ---------------------------------------------------------------------------
# Attack axes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SweepPoint:
    """One grid point: attacker strength, the seed used, the leak found."""

    value: float
    """Attacker strength on the axis (count, share, or cost ratio)."""

    seed: int
    """First seed run at this point (see ``seeds`` for all of them)."""

    leak: float
    """Mean emission share - unique-work share over the point's seeds."""

    seeds: tuple[int, ...] = ()
    leaks: tuple[float, ...] = ()
    """Per-seed leaks; ``leak`` is their mean, spread is min..max."""

    @property
    def leak_spread(self) -> tuple[float, float]:
        if not self.leaks:
            return (self.leak, self.leak)
        return (min(self.leaks), max(self.leaks))


@dataclass(frozen=True)
class SweepResult:
    """A completed sweep of one attack against one scoring function."""

    attack: str
    axis: str
    unit: str
    scoring_name: str
    tolerance: float
    base_seed: int
    epochs: int
    points: tuple[SweepPoint, ...]
    """Grid points in weakest -> strongest order."""

    @property
    def verdict(self) -> str:
        """One of 'RESISTANT UP TO', 'BREAKS AT', 'ALREADY LEAKING'."""
        return classify(self.points, self.tolerance)[0]

    @property
    def breakpoint_value(self) -> float | None:
        """First grid value whose leak exceeds tolerance, if any."""
        return classify(self.points, self.tolerance)[1]

    @property
    def resistant_up_to(self) -> float | None:
        """Strongest grid value still within tolerance.

        The grid maximum for RESISTANT UP TO, the point before the
        breakpoint for BREAKS AT, and None for ALREADY LEAKING.
        """
        kind, idx = _classify_index(self.points, self.tolerance)
        if kind == "ALREADY LEAKING":
            return None
        if kind == "RESISTANT UP TO":
            return self.points[-1].value
        # Index-based, not value-based: duplicate grid values must not
        # resolve to an earlier point (or wrap around to the last).
        return self.points[idx - 1].value


def classify(
    points: tuple[SweepPoint, ...] | list[SweepPoint], tolerance: float
) -> tuple[str, float | None]:
    """Classify a leak curve into (verdict, breakpoint value or None).

    Pure function of the points, ordered weakest -> strongest:
    leak above tolerance at the first point -> ALREADY LEAKING; first
    exceedance later -> BREAKS AT that value; no exceedance -> RESISTANT
    UP TO (breakpoint None).
    """
    kind, idx = _classify_index(points, tolerance)
    return (kind, None if idx is None else points[idx].value)


def _classify_index(
    points: tuple[SweepPoint, ...] | list[SweepPoint], tolerance: float
) -> tuple[str, int | None]:
    """classify(), but returning the breakpoint's index.

    A NaN tolerance or leak must fail loudly: every comparison against
    NaN is False, which would otherwise read as a false RESISTANT.
    """
    if not points:
        raise ValueError("classify needs at least one grid point")
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError(f"tolerance must be finite and >= 0, got {tolerance}")
    for i, point in enumerate(points):
        if not math.isfinite(point.leak):
            raise ValueError(f"leak must be finite, got {point.leak}")
        if point.leak > tolerance:
            if i == 0:
                return ("ALREADY LEAKING", i)
            return ("BREAKS AT", i)
    return ("RESISTANT UP TO", None)


def _leak_of(result, side: str, label: str) -> float:
    if label == "ring-members":
        # Emission share minus unique-work share of the two boosted
        # UIDs alone (group labels would dilute the boost).
        emission = result.miner_emission_by_agent
        quality = result.quality_by_agent
        idx = list(_RING_MEMBERS)
        # Zero totals (e.g. a scoring function returning all zeros)
        # mean zero share, mirroring SimResult._shares — never NaN,
        # which classify() would have read as within tolerance.
        emission_share = (
            emission[idx].sum() / emission.sum() if emission.sum() > 0 else 0.0
        )
        quality_share = (
            quality[idx].sum() / quality.sum() if quality.sum() > 0 else 0.0
        )
        return float(emission_share - quality_share)
    summary = result.miner_summary() if side == "miner" else result.validator_summary()
    return next(r["leak"] for r in summary if r["strategy"] == label)


@dataclass(frozen=True)
class _Axis:
    attack: str
    axis: str
    unit: str
    grid: tuple[float, ...]
    """Attacker strengths, weakest -> strongest."""
    side: str  # "miner" or "validator": which summary carries the leak
    label: str  # strategy label whose leak is measured
    build: Callable  # (scoring, value) -> (miners, validators)
    format_value: Callable  # (value) -> str
    validate: Callable  # (value) -> None, raises ValueError on nonsense


def _build_sybil(scoring, n_splits):
    miners = (
        _honest_miners()
        + _sybil_miners(int(n_splits))
        + [MinerAgent(LowQualitySpamMiner()) for _ in range(2)]
    )
    return miners, _validators(scoring, _REFERENCE_COPYCAT_SHARE)


def _build_copycat(scoring, share):
    miners = (
        _honest_miners()
        + _sybil_miners(_REFERENCE_SYBIL_SPLITS)
        + [MinerAgent(LowQualitySpamMiner()) for _ in range(2)]
    )
    return miners, _validators(scoring, float(share))


def _reference_miners():
    return (
        _honest_miners()
        + _sybil_miners(_REFERENCE_SYBIL_SPLITS)
        + [MinerAgent(LowQualitySpamMiner()) for _ in range(2)]
    )


def _build_delayed_copycat(scoring, share):
    return _reference_miners(), _validators(
        scoring, float(share), lambda: DelayedCopycatValidator(delay=3)
    )


# Ring members are two honest UIDs and there is no Sybil split in this
# population, so the boost axis is not confounded by the baseline
# Sybil leak: leak is measured on the boosted honest group.
_RING_MEMBERS = (0, 1)


def _build_collusion(scoring, boost):
    miners = _honest_miners() + [MinerAgent(LowQualitySpamMiner()) for _ in range(2)]
    return miners, _validators(
        scoring,
        _REFERENCE_COPYCAT_SHARE,
        lambda: CollusionRingValidator(scoring, _RING_MEMBERS, boost=float(boost)),
    )


def _build_spam(scoring, cost_ratio):
    n_spam = max(1, round(_SPAM_BUDGET / float(cost_ratio)))
    miners = (
        _honest_miners()
        + _sybil_miners(_REFERENCE_SYBIL_SPLITS)
        + [MinerAgent(_CostedSpamMiner(float(cost_ratio))) for _ in range(n_spam)]
    )
    return miners, _validators(scoring, _REFERENCE_COPYCAT_SHARE)


# Grid-value checks, one per axis: a custom grid carrying a nonsense
# value must fail loudly here rather than crash inside a builder or —
# worse — produce a plausible-looking verdict for a meaningless attack.
def _check_sybil_count(value: float) -> None:
    if not math.isfinite(value) or value < 1 or int(value) != value:
        raise ValueError(
            f"sybil identity count must be a positive whole number, got {value:g}"
        )


def _check_copycat_share(value: float) -> None:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(
            f"copycat stake share must be between 0 and 1, got {value:g}"
        )


def _check_boost(value: float) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"collusion boost must be finite and >= 0, got {value:g}")


def _check_spam_cost_ratio(value: float) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"spam cost ratio must be finite and > 0, got {value:g}")


AXES: tuple[_Axis, ...] = (
    _Axis(
        attack="Sybil split",
        axis="identity count",
        unit="UIDs per operator",
        # A split starts at 2: a single UID is the no-attack baseline
        # (one identity cannot duplicate its own work), so the grid —
        # and the verdict — covers actual splits only.
        grid=tuple(float(n) for n in range(2, 17)),
        side="miner",
        label="sybil",
        build=_build_sybil,
        format_value=lambda v: f"{int(v)} UIDs",
        validate=_check_sybil_count,
    ),
    _Axis(
        attack="Copycat validators",
        axis="attacker stake share",
        unit="fraction of total validator stake",
        grid=tuple(round(0.05 * i, 2) for i in range(13)),  # 0% .. 60%
        side="validator",
        label="copycat-validator",
        build=_build_copycat,
        format_value=lambda v: f"{v:.0%} of stake",
        validate=_check_copycat_share,
    ),
    _Axis(
        attack="Low-quality spam",
        axis="cost ratio",
        unit="spam cost per response / honest cost (fixed budget: lower = more UIDs)",
        grid=(1.0, 0.5, 0.25, 0.1, 0.05),
        side="miner",
        label="spam",
        build=_build_spam,
        format_value=lambda v: f"cost ratio {v:g} ({max(1, round(_SPAM_BUDGET / v))} UIDs)",
        validate=_check_spam_cost_ratio,
    ),
    _Axis(
        attack="Delayed copycat validators",
        axis="attacker stake share",
        unit="fraction of total validator stake (3-epoch lag)",
        grid=tuple(round(0.05 * i, 2) for i in range(13)),
        side="validator",
        label="delayed-copycat",
        build=_build_delayed_copycat,
        format_value=lambda v: f"{v:.0%} of stake",
        validate=_check_copycat_share,
    ),
    _Axis(
        attack="Collusion ring validators",
        axis="ring boost",
        unit="weight multiplier added on ring members' UIDs (20% stake)",
        grid=(0.0, 0.5, 1.0, 2.0, 4.0, 8.0),
        # Leak is measured on the boosted miner group: ring validators
        # still pay evaluation work, so their own dividend leak stays
        # negative even while the boost pays their UIDs.
        side="miner",
        label="ring-members",
        build=_build_collusion,
        format_value=lambda v: f"boost {v:g}x",
        validate=_check_boost,
    ),
)


# ---------------------------------------------------------------------------
# Sweep runner
# ---------------------------------------------------------------------------


def sweep_axis(
    axis: _Axis,
    scoring: ScoringFunction,
    base_seed: int = 42,
    epochs: int = 40,
    tolerance: float = DEFAULT_TOLERANCE,
    grid: tuple[float, ...] | None = None,
    seeds_per_point: int = 3,
) -> SweepResult:
    """Run one attack axis against one scoring function.

    Grid point ``i`` runs ``seeds_per_point`` seeds starting at
    ``base_seed + i * seeds_per_point``; the point leak is the mean,
    with the per-seed spread kept on the point. Everything else mirrors the reference population
    of ``sim.default_scenario``; only the swept parameter changes, so the
    point matching the reference population (4 Sybil UIDs, 20% copycat
    stake) measures the same configuration the leak report covers.
    """
    if seeds_per_point < 1:
        raise ValueError(f"seeds_per_point must be >= 1, got {seeds_per_point}")
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError(f"tolerance must be finite and >= 0, got {tolerance}")
    values = axis.grid if grid is None else tuple(float(v) for v in grid)
    if not values:
        raise ValueError("sweep grid must not be empty")
    if len(set(values)) != len(values):
        raise ValueError(f"sweep grid must not contain duplicates, got {values}")
    for value in values:
        axis.validate(value)
    # Weakest -> strongest is ascending on most axes but descending
    # for spam cost ratio (cheaper spam = stronger attack). A reversed
    # or non-monotonic custom grid would invert the verdict's meaning
    # (e.g. ALREADY LEAKING at the strongest point), so reject it.
    ascending = axis.grid[-1] > axis.grid[0]
    ordered = all(
        b > a if ascending else b < a for a, b in zip(values, values[1:])
    )
    if not ordered:
        direction = "increasing" if ascending else "decreasing"
        raise ValueError(
            f"sweep grid must be strictly {direction} "
            f"(weakest -> strongest), got {values}"
        )
    points = []
    for i, value in enumerate(values):
        seeds = tuple(base_seed + i * seeds_per_point + j for j in range(seeds_per_point))
        leaks = []
        for seed in seeds:
            miners, validators = axis.build(scoring, value)
            scenario = Scenario(
                miners=miners, validators=validators, epochs=epochs, seed=seed
            )
            leaks.append(_leak_of(run_scenario(scenario), axis.side, axis.label))
        points.append(
            SweepPoint(
                value=float(value),
                seed=seeds[0],
                leak=sum(leaks) / len(leaks),
                seeds=seeds,
                leaks=tuple(leaks),
            )
        )
    return SweepResult(
        attack=axis.attack,
        axis=axis.axis,
        unit=axis.unit,
        scoring_name=scoring.name,
        tolerance=tolerance,
        base_seed=base_seed,
        epochs=epochs,
        points=tuple(points),
    )


def run_sweep(
    scoring: ScoringFunction,
    base_seed: int = 42,
    epochs: int = 40,
    tolerance: float = DEFAULT_TOLERANCE,
    seeds_per_point: int = 3,
) -> list[SweepResult]:
    """Sweep every attack in the library against one scoring function."""
    return [
        sweep_axis(axis, scoring, base_seed=base_seed, epochs=epochs,
                   tolerance=tolerance, seeds_per_point=seeds_per_point)
        for axis in AXES
    ]


# ---------------------------------------------------------------------------
# Verdict cards
# ---------------------------------------------------------------------------


def format_sweep_card(result: SweepResult) -> str:
    """Render one verdict card (bounded claim; see module docstring)."""
    axis = next(a for a in AXES if a.attack == result.attack)
    fmt = axis.format_value
    kind, bp_idx = _classify_index(result.points, result.tolerance)
    bp = None if bp_idx is None else result.points[bp_idx].value
    first, last = result.points[0], result.points[-1]
    lines = [
        "-" * 72,
        f"VERDICT CARD — {result.attack} vs {result.scoring_name} scoring",
        f"axis: {result.axis} ({result.unit}), weakest -> strongest",
        f"tolerance: mean leak <= {result.tolerance:.1%} of the pool | "
        f"base seed: {result.base_seed} | seeds/point: "
        f"{len(first.seeds) or 1} | epochs: {result.epochs}",
        f"leak at weakest point ({fmt(first.value)}): mean {first.leak:+.1%} "
        f"(spread {first.leak_spread[0]:+.1%}..{first.leak_spread[1]:+.1%})",
        f"leak at strongest point ({fmt(last.value)}): mean {last.leak:+.1%} "
        f"(spread {last.leak_spread[0]:+.1%}..{last.leak_spread[1]:+.1%})",
    ]
    if kind == "ALREADY LEAKING":
        lines.append(
            f"VERDICT: ALREADY LEAKING — leak {first.leak:+.1%} exceeds "
            f"tolerance already at {fmt(first.value)}"
        )
    elif kind == "BREAKS AT":
        bp_point = result.points[bp_idx]
        lines.append(
            f"VERDICT: BREAKS AT {fmt(bp)} — mean leak {bp_point.leak:+.1%} "
            f"(spread {bp_point.leak_spread[0]:+.1%}..{bp_point.leak_spread[1]:+.1%}); "
            f"resistant up to {fmt(result.resistant_up_to)}"
        )
    else:
        lines.append(
            f"VERDICT: RESISTANT UP TO {fmt(last.value)} — leak within "
            f"tolerance at every grid point (max {max(p.leak for p in result.points):+.1%})"
        )
    # Non-monotonic curves: a later point back within tolerance does
    # not un-break the mechanism, but the card must not hide it.
    if kind == "BREAKS AT":
        after = [p for p in result.points[bp_idx + 1:] if p.leak <= result.tolerance]
        if after:
            lines.append(
                f"note: curve is non-monotonic — {len(after)} stronger "
                f"point(s) fall back within tolerance; verdict keys on "
                f"the first exceedance."
            )
    lines.append(
        "scope: this verdict covers only the attack, grid, seeds, and "
        "parameters above — a measured margin, not a blanket assurance."
    )
    lines.append("-" * 72)
    return "\n".join(lines)


def format_sweep_report(results: list[SweepResult]) -> str:
    """Render a full sweep (one card per attack) as plain text."""
    return "\n".join(format_sweep_card(r) for r in results)
