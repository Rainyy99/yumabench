"""CLI entry: ``python -m subnet_stress``.

Runs the default population twice — once against the naive quality-only
scoring function (the vulnerable baseline) and once against the reference
quality+novelty mechanism — and prints the emission-leak report for each,
so a mechanism designer can see exactly what the defense buys.
"""

from __future__ import annotations

from .report import format_report
from .scoring import QualityNoveltyScoring, QualityOnlyScoring
from .sim import default_scenario, run_scenario


def main() -> None:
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


if __name__ == "__main__":
    main()
