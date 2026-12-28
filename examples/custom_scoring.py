"""Plugin example, end to end: your scoring function, attacked.

Run: python examples/custom_scoring.py
"""
import numpy as np

from subnet_stress import ScoringFunction, default_scenario, run_scenario
from subnet_stress.report import format_report


class MedianTrimScoring(ScoringFunction):
    """Example mechanism: quality, zeroed below the median quality."""

    name = "median-trim"

    def score(self, responses, observed_quality):
        q = np.clip(np.asarray(observed_quality, dtype=float), 0.0, None)
        return np.where(q >= np.median(q), q, 0.0)


def main() -> None:
    scenario = default_scenario(scoring=MedianTrimScoring(), seed=42, epochs=40)
    print(format_report(run_scenario(scenario),
                        "EXAMPLE - median-trim scoring under attack"))


if __name__ == "__main__":
    main()
