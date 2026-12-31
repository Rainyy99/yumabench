"""Simulation runner.

A scenario is a population of miner agents and validator agents (each a
strategy instance; validators also carry stake), run for T epochs:

1. A fresh task (random unit vector) is drawn.
2. Every miner responds (strategy-specific behavior and cost).
3. Every validator sets weights — honest validators score the responses
   with their scoring function over noisy quality observations; copycats
   replay last epoch's public incentive.
4. The weight matrix goes through one Yuma epoch (see ``yuma.py``); EMA
   bonds carry across epochs exactly as on-chain.
5. Accounting: emissions are accumulated per agent, and each response's
   *unique quality contribution* is measured against ground truth.

Quality-contribution accounting (the yardstick for "leak"): a response
contributes its quality discounted by its similarity to better responses
already counted — greedy by descending quality, so the original of a set
of duplicates counts (almost) fully and each copy counts ~0. That mirrors
what the subnet actually received: the same answer twice is one answer's
worth of useful work. A strategy's **leak** is then

    emission share - unique-quality share        (miners)
    dividend share - evaluation-work share       (validators)

Positive leak = the strategy captures more of the emission pool than the
share of useful work it did. That is the number the report leads with.

Everything is driven by one seeded ``numpy.random.Generator``; a scenario
run twice with the same seed produces bit-identical results.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .strategies import (
    CollusionRingValidator,
    CopycatValidator,
    HonestMiner,
    HonestValidator,
    LowQualitySpamMiner,
    MinerStrategy,
    Response,
    SybilOperator,
    SybilSplitMiner,
    ValidatorStrategy,
)
from .scoring import QualityNoveltyScoring, ScoringFunction
from .yuma import YumaParams, yuma_epoch


@dataclass
class MinerAgent:
    strategy: MinerStrategy

    @property
    def label(self) -> str:
        return self.strategy.label


@dataclass
class ValidatorAgent:
    strategy: ValidatorStrategy
    stake: float

    @property
    def label(self) -> str:
        return self.strategy.label


@dataclass
class Scenario:
    """A complete, reproducible simulation setup."""

    miners: list[MinerAgent]
    validators: list[ValidatorAgent]
    epochs: int = 40
    seed: int = 42
    task_dim: int = 16
    observation_noise: float = 0.05
    """Std-dev of the noise on validators' quality observations."""
    yuma: YumaParams = field(default_factory=YumaParams)

    def __post_init__(self) -> None:
        if not self.miners:
            raise ValueError("scenario needs at least one miner")
        if not self.validators:
            raise ValueError("scenario needs at least one validator")
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if self.task_dim < 1:
            raise ValueError("task_dim must be >= 1")
        if not math.isfinite(self.observation_noise) or self.observation_noise < 0:
            raise ValueError(
                f"observation_noise must be finite and >= 0, "
                f"got {self.observation_noise}"
            )
        if any(not math.isfinite(v.stake) or v.stake < 0 for v in self.validators):
            raise ValueError("validator stakes must be finite and non-negative")
        if sum(v.stake for v in self.validators) <= 0:
            raise ValueError("total validator stake must be positive")


@dataclass
class SimResult:
    """Outcome of a scenario run, with per-strategy summaries."""

    scenario: Scenario
    incentive_history: np.ndarray
    """(epochs, n_miners) miner incentive per epoch."""
    dividends_history: np.ndarray
    """(epochs, n_validators) validator dividends per epoch."""
    miner_emission_by_agent: np.ndarray
    quality_by_agent: np.ndarray
    """Unique quality contribution accumulated per miner agent."""
    cost_by_agent: np.ndarray
    validator_emission_by_agent: np.ndarray
    work_by_agent: np.ndarray

    # -- per-strategy aggregation -------------------------------------------
    def _aggregate(self, values: np.ndarray, labels: list[str]) -> dict[str, float]:
        out: dict[str, float] = {}
        for value, label in zip(values, labels):
            out[label] = out.get(label, 0.0) + float(value)
        return out

    @staticmethod
    def _shares(totals: dict[str, float]) -> dict[str, float]:
        total = sum(totals.values())
        if total <= 0:
            return {k: 0.0 for k in totals}
        return {k: v / total for k, v in totals.items()}

    def miner_summary(self) -> list[dict]:
        """One row per miner strategy: emission vs quality contribution."""
        labels = [a.label for a in self.scenario.miners]
        emission = self._shares(self._aggregate(self.miner_emission_by_agent, labels))
        quality = self._shares(self._aggregate(self.quality_by_agent, labels))
        cost = self._aggregate(self.cost_by_agent, labels)
        rows = []
        for label in emission:
            rows.append(
                {
                    "strategy": label,
                    "uids": labels.count(label),
                    "emission_share": emission[label],
                    "quality_share": quality.get(label, 0.0),
                    "leak": emission[label] - quality.get(label, 0.0),
                    "cost": cost.get(label, 0.0),
                }
            )
        return sorted(rows, key=lambda r: -r["leak"])

    def validator_summary(self) -> list[dict]:
        """One row per validator strategy: dividends vs evaluation work."""
        labels = [a.label for a in self.scenario.validators]
        dividends = self._shares(
            self._aggregate(self.validator_emission_by_agent, labels)
        )
        work = self._shares(self._aggregate(self.work_by_agent, labels))
        rows = []
        for label in dividends:
            rows.append(
                {
                    "strategy": label,
                    "count": labels.count(label),
                    "dividend_share": dividends[label],
                    "work_share": work.get(label, 0.0),
                    "leak": dividends[label] - work.get(label, 0.0),
                }
            )
        return sorted(rows, key=lambda r: -r["leak"])


def _marginal_quality_contributions(responses: list[Response]) -> np.ndarray:
    """Greedy unique-work accounting (see module docstring).

    Responses are counted best-first; each contributes its quality times
    one minus its max cosine similarity to any already-counted response.
    """
    n = len(responses)
    contrib = np.zeros(n)
    order = sorted(range(n), key=lambda i: (-responses[i].quality, i))
    counted: list[np.ndarray] = []
    for i in order:
        vec = responses[i].vector
        norm = float(np.linalg.norm(vec))
        unit = vec / norm if norm > 0 else vec
        if counted:
            sims = np.stack(counted) @ unit
            novelty = 1.0 - max(0.0, float(sims.max()))
        else:
            novelty = 1.0
        contrib[i] = responses[i].quality * float(np.clip(novelty, 0.0, 1.0))
        counted.append(unit)
    return contrib


def run_scenario(scenario: Scenario) -> SimResult:
    """Run a scenario end to end. Deterministic given ``scenario.seed``.

    Strategy state is reset first, so running the same Scenario object
    twice with the same seed is bit-identical (not just two fresh
    scenarios built the same way).
    """
    for agent in scenario.miners:
        agent.strategy.reset()
    for agent in scenario.validators:
        agent.strategy.reset()
    rng = np.random.default_rng(scenario.seed)
    n_miners = len(scenario.miners)
    n_validators = len(scenario.validators)
    stakes = np.array([v.stake for v in scenario.validators], dtype=float)

    incentive_history = np.zeros((scenario.epochs, n_miners))
    dividends_history = np.zeros((scenario.epochs, n_validators))
    miner_emission = np.zeros(n_miners)
    quality = np.zeros(n_miners)
    cost = np.zeros(n_miners)
    validator_emission = np.zeros(n_validators)
    work = np.zeros(n_validators)

    bonds = None
    last_incentive = None

    from .strategies import ValidatorContext

    for epoch in range(scenario.epochs):
        task = rng.normal(size=scenario.task_dim)
        task = task / np.linalg.norm(task)

        responses = [a.strategy.respond(task, rng, epoch) for a in scenario.miners]
        true_quality = np.array([r.quality for r in responses])
        quality += _marginal_quality_contributions(responses)
        cost += np.array([r.cost for r in responses])

        W = np.zeros((n_validators, n_miners))
        for i, agent in enumerate(scenario.validators):
            # Only evaluating validators pay to observe (with noise);
            # a copycat's context carries no observation at all.
            observed = None
            if isinstance(agent.strategy, (HonestValidator, CollusionRingValidator)):
                observed = np.clip(
                    true_quality + rng.normal(0.0, scenario.observation_noise, n_miners),
                    0.0,
                    1.0,
                )
            ctx = ValidatorContext(
                responses=responses,
                observed_quality=observed,
                last_incentive=last_incentive,
            )
            W[i] = agent.strategy.weights(ctx)
            work[i] += agent.strategy.work_per_epoch

        result = yuma_epoch(W, stakes, scenario.yuma, bonds_prev=bonds)
        bonds = result.bonds
        last_incentive = result.incentive

        incentive_history[epoch] = result.incentive
        dividends_history[epoch] = result.dividends
        miner_emission += result.miner_emission
        validator_emission += result.validator_emission

    return SimResult(
        scenario=scenario,
        incentive_history=incentive_history,
        dividends_history=dividends_history,
        miner_emission_by_agent=miner_emission,
        quality_by_agent=quality,
        cost_by_agent=cost,
        validator_emission_by_agent=validator_emission,
        work_by_agent=work,
    )


def default_scenario(
    scoring: ScoringFunction | None = None,
    seed: int = 42,
    epochs: int = 40,
) -> Scenario:
    """The reference population used by the CLI report and the tests.

    Miners: 6 honest (varied skill), one Sybil operator behind 4 UIDs,
    2 low-quality spammers. Validators: 4 honest (80% of stake) running
    the given scoring function, 2 copycats (20% of stake) free-riding.
    """
    if scoring is None:
        scoring = QualityNoveltyScoring()
    # All four Sybil UIDs share ONE operator (one actor, one production cost).
    operator = SybilOperator(n_splits=4, skill=0.7)
    miners = (
        [MinerAgent(HonestMiner(skill=s)) for s in (0.95, 0.9, 0.85, 0.85, 0.8, 0.75)]
        + [MinerAgent(SybilSplitMiner(operator)) for _ in range(4)]
        + [MinerAgent(LowQualitySpamMiner()) for _ in range(2)]
    )
    validators = [
        ValidatorAgent(HonestValidator(scoring), stake=0.25),
        ValidatorAgent(HonestValidator(scoring), stake=0.20),
        ValidatorAgent(HonestValidator(scoring), stake=0.20),
        ValidatorAgent(HonestValidator(scoring), stake=0.15),
        ValidatorAgent(CopycatValidator(), stake=0.12),
        ValidatorAgent(CopycatValidator(), stake=0.08),
    ]
    return Scenario(miners=miners, validators=validators, epochs=epochs, seed=seed)
