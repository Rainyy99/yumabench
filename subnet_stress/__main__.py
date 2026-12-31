"""CLI entry: ``python -m subnet_stress``.

With no arguments, runs the default population twice — once against the
naive quality-only scoring function (the vulnerable baseline) and once
against the reference quality+novelty mechanism — and prints the
emission-leak report for each, so a mechanism designer can see exactly
what the defense buys.

With ``sweep``, runs the breakpoint sweep instead (see ``sweep.py``):
for each attack, attacker strength is swept across a deterministic grid
and a verdict card is printed per attack and mechanism.

    python -m subnet_stress sweep [--tolerance 0.01] [--seed 42] [--epochs 40] [--seeds 3]
"""

from __future__ import annotations

import math
import sys

from .report import format_report
from .scoring import QualityNoveltyScoring, QualityOnlyScoring
from .sim import default_scenario, run_scenario
from .case_studies.sn50_synth import run_case_study
from .diffing import diff_results, format_diff
from .sweep import DEFAULT_TOLERANCE, format_sweep_card, run_sweep

HELP = """YumaBench - incentive-mechanism stress-tester for Bittensor subnets

Usage:
  python -m subnet_stress [--seed 42] [--epochs 40]
                                          leak report, both reference mechanisms
  python -m subnet_stress sweep [--tolerance 0.01] [--seed 42] [--epochs 40] [--seeds 3]
  python -m subnet_stress diff [--seed 42] [--epochs 40]
                                          mechanism regression diff
  python -m subnet_stress sn50 [--seed 42] [--paths 200]
                                          SN50 Synth crypto-24h case study
  python -m subnet_stress --help          this help
"""

_SCORINGS = (QualityOnlyScoring, QualityNoveltyScoring)


def _reports(seed: int = 42, epochs: int = 40) -> None:
    naive = run_scenario(default_scenario(scoring=QualityOnlyScoring(), seed=seed, epochs=epochs))
    print(
        format_report(
            naive,
            "SCENARIO A — naive mechanism (quality-only scoring, no duplicate defense)",
        )
    )
    print()
    defended = run_scenario(default_scenario(scoring=QualityNoveltyScoring(), seed=seed, epochs=epochs))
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
    seeds = 3
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("--tolerance", "--seed", "--epochs", "--seeds") and i + 1 < len(argv):
            value = argv[i + 1]
            try:
                if arg == "--tolerance":
                    tolerance = float(value)
                elif arg == "--seed":
                    seed = int(value)
                elif arg == "--seeds":
                    seeds = int(value)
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
    if not math.isfinite(tolerance) or tolerance < 0:
        raise SystemExit(
            f"invalid --tolerance: {tolerance} (must be finite and >= 0)")
    if seeds < 1:
        raise SystemExit(f"invalid --seeds: {seeds} (must be >= 1)")
    for scoring_cls in _SCORINGS:
        scoring = scoring_cls()
        print(f"### Breakpoint sweep — {scoring.name} scoring")
        for result in run_sweep(
            scoring, base_seed=seed, epochs=epochs, tolerance=tolerance,
            seeds_per_point=seeds,
        ):
            print(format_sweep_card(result))
        print()


def _sn50(argv: list[str]) -> None:
    seed, paths = 42, 200
    i = 0
    while i < len(argv):
        if argv[i] in ("--seed", "--paths") and i + 1 < len(argv):
            try:
                value = int(argv[i + 1])
            except ValueError:
                raise SystemExit(f"invalid value for {argv[i]}: {argv[i+1]!r}") from None
            if argv[i] == "--seed":
                seed = value
            else:
                paths = value
            i += 2
        elif argv[i] in ("--help", "-h"):
            print(HELP); return
        else:
            raise SystemExit(f"unknown sn50 argument: {argv[i]!r}")
    if seed < 0 or paths < 1:
        raise SystemExit("invalid --seed/--paths (seed >= 0, paths >= 1)")
    print(run_case_study(seed=seed, n_paths=paths).format())


def main() -> None:
    argv = sys.argv[1:]
    if not argv:
        _reports()
    elif argv[0] in ("--seed", "--epochs"):
        seed, epochs, i = 42, 40, 0
        while i < len(argv):
            if argv[i] in ("--seed", "--epochs") and i + 1 < len(argv):
                try:
                    value = int(argv[i + 1])
                except ValueError:
                    raise SystemExit(f"invalid value for {argv[i]}: {argv[i+1]!r}") from None
                if argv[i] == "--seed":
                    seed = value
                else:
                    epochs = value
                i += 2
            else:
                raise SystemExit(f"unknown report argument: {argv[i]!r}")
        if seed < 0 or epochs < 1:
            raise SystemExit("invalid --seed/--epochs (seed >= 0, epochs >= 1)")
        _reports(seed=seed, epochs=epochs)
    elif argv[0] in ("--help", "-h", "help"):
        print(HELP)
    elif argv[0] == "sweep":
        if any(a in ("--help", "-h") for a in argv[1:]):
            print(HELP)
        else:
            _sweep(argv[1:])
    elif argv[0] == "diff":
        seed, epochs, i = 42, 40, 1
        while i < len(argv):
            if argv[i] in ("--seed", "--epochs") and i + 1 < len(argv):
                try:
                    value = int(argv[i + 1])
                except ValueError:
                    raise SystemExit(
                        f"invalid value for {argv[i]}: {argv[i+1]!r}") from None
                if argv[i] == "--seed":
                    seed = value
                else:
                    epochs = value
                i += 2
            elif argv[i] in ("--help", "-h"):
                print(HELP); return
            else:
                raise SystemExit(f"unknown diff argument: {argv[i]!r}")
        if seed < 0 or epochs < 1:
            raise SystemExit("invalid --seed/--epochs (seed >= 0, epochs >= 1)")
        before = run_scenario(default_scenario(
            scoring=QualityOnlyScoring(), seed=seed, epochs=epochs))
        after = run_scenario(default_scenario(
            scoring=QualityNoveltyScoring(), seed=seed, epochs=epochs))
        print(format_diff(diff_results(before, after),
                          f"REGRESSION DIFF quality-only -> quality+novelty "
                          f"(seed={seed} epochs={epochs})"))
    elif argv[0] == "sn50":
        _sn50(argv[1:])
    else:
        raise SystemExit(
            f"unknown command: {argv[0]!r} (expected 'sweep', 'diff', 'sn50', '--help', or no arguments)")


if __name__ == "__main__":
    main()
