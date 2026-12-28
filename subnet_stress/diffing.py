"""Mechanism regression diffing: same population, two mechanisms.

Run the identical scenario (same seed, epochs, population) under two
scoring functions and diff per-strategy emission share and leak, so a
mechanism change is reviewed as numbers, not vibes. Deterministic:
both runs share the seed, so every delta is mechanism, not noise
beyond the stated seed.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DiffRow:
    strategy: str
    emission_before: float
    emission_after: float
    leak_before: float
    leak_after: float

    @property
    def emission_delta(self) -> float:
        return self.emission_after - self.emission_before

    @property
    def leak_delta(self) -> float:
        return self.leak_after - self.leak_before


def _by_strategy(summary: list[dict]) -> dict[str, dict]:
    return {row["strategy"]: row for row in summary}


def diff_results(before, after) -> list[DiffRow]:
    """Diff two SimResults (miner side) by strategy label."""
    b = _by_strategy(before.miner_summary())
    a = _by_strategy(after.miner_summary())
    rows = []
    for strategy in sorted(set(b) | set(a)):
        rb, ra = b.get(strategy, {}), a.get(strategy, {})
        rows.append(DiffRow(
            strategy=strategy,
            emission_before=float(rb.get("emission_share", 0.0)),
            emission_after=float(ra.get("emission_share", 0.0)),
            leak_before=float(rb.get("leak", 0.0)),
            leak_after=float(ra.get("leak", 0.0)),
        ))
    return rows


def format_diff(rows: list[DiffRow], title: str) -> str:
    lines = [title, f"{'strategy':<16} {'emission':>18} {'leak':>18}"]
    for r in rows:
        lines.append(
            f"{r.strategy:<16} "
            f"{r.emission_before:7.1%}->{r.emission_after:6.1%} ({r.emission_delta:+.1%}) "
            f"{r.leak_before:+7.1%}->{r.leak_after:+6.1%} ({r.leak_delta:+.1%})"
        )
    return "\n".join(lines)
