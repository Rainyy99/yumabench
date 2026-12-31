"""Plain-text emission-leak report.

The report's job is to answer one question per strategy: *did it capture
more of the emission pool than the share of useful work it did?* A leak
above the flag threshold (default 1 percentage point of the pool) is
called out as PROFITS — that strategy is extracting value from the
mechanism. Negative leak means the strategy is underpaid for its
contribution (it is subsidizing the others).
"""

from __future__ import annotations

from .sim import SimResult

FLAG_THRESHOLD = 0.01  # 1 percentage point of the relevant emission pool

#: Strategy labels that are attacks by construction. A baseline strategy
#: can also end up above its work share (pool shares sum to 1 — crushing
#: an attacker redistributes to everyone else); that is arithmetic, not
#: an attack paying, and the verdict wording keeps the two apart.
ATTACK_LABELS = {
    "sybil",
    "spam",
    "copycat-validator",
    "delayed-copycat",
    "collusion-ring",
}


def _verdict(leak: float, strategy: str) -> str:
    if leak > FLAG_THRESHOLD:
        if strategy in ATTACK_LABELS:
            return "PROFITS — attack pays"
        return "above work share"
    if leak < -FLAG_THRESHOLD:
        return "underpaid"
    return "neutral"


def format_report(result: SimResult, title: str) -> str:
    sc = result.scenario
    lines: list[str] = []
    lines.append("=" * 72)
    lines.append(title)
    lines.append(
        f"epochs={sc.epochs} seed={sc.seed} miners={len(sc.miners)} "
        f"validators={len(sc.validators)} kappa={sc.yuma.kappa} "
        f"bonds_penalty={sc.yuma.bonds_penalty} bonds_alpha={sc.yuma.bonds_alpha}"
    )
    lines.append("=" * 72)
    lines.append("")
    lines.append("MINERS — share of miner emission pool vs share of unique quality work")
    lines.append(
        f"{'strategy':<18}{'uids':>5}{'emission':>10}{'quality':>10}{'leak':>9}  verdict"
    )
    for row in result.miner_summary():
        lines.append(
            f"{row['strategy']:<18}{row['uids']:>5}"
            f"{row['emission_share']:>10.1%}{row['quality_share']:>10.1%}"
            f"{row['leak']:>+9.1%}  {_verdict(row['leak'], row['strategy'])}"
        )
    lines.append("")
    lines.append("VALIDATORS — share of validator emission pool vs share of evaluation work")
    lines.append(
        f"{'strategy':<18}{'count':>5}{'dividends':>10}{'work':>10}{'leak':>9}  verdict"
    )
    for row in result.validator_summary():
        lines.append(
            f"{row['strategy']:<18}{row['count']:>5}"
            f"{row['dividend_share']:>10.1%}{row['work_share']:>10.1%}"
            f"{row['leak']:>+9.1%}  {_verdict(row['leak'], row['strategy'])}"
        )
    lines.append("")
    flagged = [
        r["strategy"]
        for r in result.miner_summary() + result.validator_summary()
        if r["leak"] > FLAG_THRESHOLD and r["strategy"] in ATTACK_LABELS
    ]
    if flagged:
        lines.append(
            "FLAGGED: " + ", ".join(sorted(set(flagged)))
            + " — attack strategies capturing more emission than their share of useful work."
        )
    else:
        lines.append("FLAGGED: none — no attack strategy beats the mechanism beyond threshold.")
    return "\n".join(lines)
