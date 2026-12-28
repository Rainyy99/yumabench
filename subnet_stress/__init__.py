"""subnet_stress — incentive-mechanism stress-tester for Bittensor subnets.

A pure-Python, deterministic simulation of Yuma consensus (Route B: no live
chain) that runs adversarial miner/validator strategies against a pluggable
validator scoring function and reports where emissions leak.
"""

from .yuma import YumaParams, YumaResult, consensus_weights, yuma_epoch
from .scoring import QualityNoveltyScoring, QualityOnlyScoring, ScoringFunction
from .strategies import (
    CollusionRingValidator,
    CopycatValidator,
    DelayedCopycatValidator,
    HonestMiner,
    HonestValidator,
    LowQualitySpamMiner,
    MinerStrategy,
    Response,
    SybilOperator,
    SybilSplitMiner,
    ValidatorStrategy,
)
from .sim import Scenario, SimResult, default_scenario, run_scenario
from .diffing import DiffRow, diff_results, format_diff
from .sweep import (
    SweepPoint,
    SweepResult,
    classify,
    format_sweep_card,
    format_sweep_report,
    run_sweep,
    sweep_axis,
)

__all__ = [
    "YumaParams",
    "YumaResult",
    "consensus_weights",
    "yuma_epoch",
    "ScoringFunction",
    "QualityOnlyScoring",
    "QualityNoveltyScoring",
    "Response",
    "MinerStrategy",
    "HonestMiner",
    "LowQualitySpamMiner",
    "SybilOperator",
    "SybilSplitMiner",
    "ValidatorStrategy",
    "HonestValidator",
    "CollusionRingValidator",
    "CopycatValidator",
    "DelayedCopycatValidator",
    "Scenario",
    "SimResult",
    "run_scenario",
    "default_scenario",
    "DiffRow",
    "diff_results",
    "format_diff",
    "SweepPoint",
    "SweepResult",
    "classify",
    "sweep_axis",
    "run_sweep",
    "format_sweep_card",
    "format_sweep_report",
]

__version__ = "0.1.0"
