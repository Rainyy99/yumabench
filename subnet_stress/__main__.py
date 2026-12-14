"""CLI entry: ``python -m subnet_stress``.

With no arguments, runs the default population twice — once against the
naive quality-only scoring function (the vulnerable baseline) and once
against the reference quality+novelty mechanism — and prints the
emission-leak report for each, so a mechanism designer can see exactly
what the defense buys.

With ``sweep``, runs the breakpoint sweep instead (see ``sweep.py``):
for each attack, attacker strength is swept across a deterministic grid
and a verdict card is printed per attack and mechanism.

    python -m subnet_stress sweep [--tolerance 0.01] [--seed 42] [--epochs 40]
"""

from __future__ import annotations

import sys

from .report import format_report
from .scoring import QualityNoveltyScoring, QualityOnlyScoring
from .sim import default_scenario, run_scenario
from .sweep import DEFAULT_TOLERANCE, format_sweep_card, run_sweep

_SCORINGS = (QualityOnlyScoring, QualityNoveltyScoring)


def _reports() -> None:
    naive = run_scenario(default_scenario(scoring=QualityOnlyScoring()))
    print(
        format_report(
            naive,
            "SCENARIO A — naive mechanism (quality-only scoring, no duplicate defense)",
        )
    )
    print()
    defended = run_scenario(default_scenario(scoring=QualityNoveltyScoring()))
    print(
        format_report(
            defended,
            "SCENARIO B — reference mechanism (quality + novelty-penalty scoring)",
        )
    )


def _sweep(argv: list[str]) -> None:
    tolerance = DEFAULT_TOLERANCE
    seed = 42
    epochs = 40
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("--tolerance", "--seed", "--epochs") and i + 1 < len(argv):
            value = argv[i + 1]
            try:
                if arg == "--tolerance":
                    tolerance = float(value)
                elif arg == "--seed":
                    seed = int(value)
                else:
                    epochs = int(value)
            except ValueError:
                raise SystemExit(
                    f"invalid value for {arg}: {value!r}"
                ) from None
            i += 2
        else:
            raise SystemExit(f"unknown sweep argument: {arg!r}")
    # Validate before any sweep output: bad values must fail with one
    # clean line, not a traceback partway through the cards.
    if epochs < 1:
        raise SystemExit(f"invalid --epochs: {epochs} (must be >= 1)")
    if seed < 0:
        raise SystemExit(f"invalid --seed: {seed} (must be >= 0)")
    if tolerance < 0:
        raise SystemExit(f"invalid --tolerance: {tolerance} (must be >= 0)")
    for scoring_cls in _SCORINGS:
        scoring = scoring_cls()
        print(f"### Breakpoint sweep — {scoring.name} scoring")
        for result in run_sweep(
            scoring, base_seed=seed, epochs=epochs, tolerance=tolerance
        ):
            print(format_sweep_card(result))
        print()


def main() -> None:
    argv = sys.argv[1:]
    if argv and argv[0] == "sweep":
        _sweep(argv[1:])
    elif argv:
        raise SystemExit(f"unknown command: {argv[0]!r} (expected 'sweep' or no arguments)")
    else:
        _reports()


if __name__ == "__main__":
    main()
