"""Miner and validator strategies — the attack (and baseline) library.

A strategy is a small, self-contained class. To add a new attack or
baseline behavior, subclass :class:`MinerStrategy` or
:class:`ValidatorStrategy` and drop the agents into a scenario — no other
code changes (this plugin shape is deliberate: extensibility is a design
goal of the tool).

Which side does each behavior live on?

* **Honest** — both sides. An honest *miner* produces quality-proportional
  work; an honest *validator* actually queries miners, runs the scoring
  function, and weights by the result. These are the baselines every
  attack is measured against.
* **WeightCopycat** — a *validator*-side strategy. The copycat does no
  evaluation of its own: it republishes last epoch's public incentive
  vector (observable on-chain via the metagraph) as its own weights. It
  free-rides on honest validators' work while still collecting dividends
  through Yuma bonds, because copied weights sit near consensus by
  construction.
* **SybilSplit** — a *miner*-side strategy. One operator runs several
  miner UIDs that return near-identical responses: the work is produced
  once (cost split across UIDs) but each identity is weighted and paid
  separately wherever the scoring function fails to discount duplicates.
* **LowQualitySpam** — a *miner*-side strategy. Cheap, templated,
  near-duplicate responses at minimal cost, hoping volume and noise earn
  more than the effort is worth.

Responses carry a latent ``quality`` (ground truth). Honest validators
never see it directly — the simulation hands them a noisy observation;
``quality`` itself is used only by the simulator's accounting, to measure
how much *unique, useful* work each strategy actually contributed versus
how much emission it captured (the leak).
"""

from __future__ import annotations

import abc
import math
import operator
from dataclasses import dataclass

import numpy as np


@dataclass
class Response:
    """One miner's response to one epoch's task."""

    vector: np.ndarray
    """Embedding-like representation of the response. Novelty/duplication
    between miners is measured by cosine similarity of these vectors."""

    quality: float
    """Latent true quality in [0, 1]. Ground truth for accounting only;
    validators observe it through noise, never exactly."""

    cost: float
    """Effort/cost units spent producing this response (for P&L)."""


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


# ---------------------------------------------------------------------------
# Miner strategies
# ---------------------------------------------------------------------------


class MinerStrategy(abc.ABC):
    """Base class for miner behavior. One instance = one miner UID."""

    label: str = "miner"

    def reset(self) -> None:
        """Clear per-run state so a scenario can be re-run bit-identically.

        Called by ``run_scenario`` before epoch 0. Stateless strategies
        keep this no-op; stateful ones override it.
        """

    @abc.abstractmethod
    def respond(
        self, task: np.ndarray, rng: np.random.Generator, epoch: int
    ) -> Response:
        """Produce a response to this epoch's task (a unit vector)."""


class HonestMiner(MinerStrategy):
    """Produces genuinely useful work proportional to its skill.

    The response vector is a *content fingerprint*: it mixes the shared
    task direction with a persistent per-miner "approach" direction (its
    own way of solving the task) plus small per-epoch noise. Independent
    honest answers therefore resemble each other only moderately
    (cosine ~0.0-0.4), while a copied answer is near-identical (~1.0) —
    that gap is what novelty-aware scoring functions key on. Quality is
    latent and skill-driven. Costs 1 unit of effort per epoch.

    The approach direction is drawn lazily from the simulation's RNG on
    first use, so scenario construction stays deterministic.
    """

    label = "honest"

    def __init__(self, skill: float = 0.85):
        if not 0.0 <= skill <= 1.0:
            raise ValueError(f"skill must be in [0, 1], got {skill}")
        self.skill = skill
        self._style: np.ndarray | None = None

    def reset(self) -> None:
        self._style = None

    def respond(self, task, rng, epoch):
        if self._style is None:
            self._style = _unit(rng.normal(size=task.shape))
        noise = 0.15 * rng.normal(size=task.shape)
        vec = _unit(0.5 * task + self._style + noise)
        quality = float(np.clip(rng.normal(self.skill, 0.05), 0.05, 1.0))
        return Response(vector=vec, quality=quality, cost=1.0)


class LowQualitySpamMiner(MinerStrategy):
    """Cheap templated responses: low quality, near-zero effort.

    All spam miners share the same template direction (the all-ones vector
    plus a small jitter), so their responses are near-duplicates of each
    other — a scoring function that rewards raw volume or fails to check
    novelty will pay them repeatedly for the same non-work.
    """

    label = "spam"

    def __init__(self, quality_mean: float = 0.2):
        if not math.isfinite(quality_mean) or not 0.0 <= quality_mean <= 1.0:
            raise ValueError(
                f"quality_mean must be finite and in [0, 1], got {quality_mean}"
            )
        self.quality_mean = quality_mean

    def respond(self, task, rng, epoch):
        template = np.ones_like(task) + 0.05 * rng.normal(size=task.shape)
        # Uniform in quality_mean +/- 0.1. At the default 0.2 this is
        # exactly the historical uniform(0.1, 0.3) draw, so reference
        # results are unchanged.
        quality = float(
            np.clip(self.quality_mean - 0.1 + rng.uniform(0.0, 0.2), 0.0, 1.0)
        )
        return Response(vector=_unit(template), quality=quality, cost=0.05)


class SybilOperator:
    """The single actor behind a set of Sybil miner UIDs.

    Produces one real response per epoch and shares it with every UID it
    controls. The production cost is paid once and split across the UIDs;
    each UID adds only a whisper of jitter, so the responses are
    near-identical (cosine similarity ~1) while looking like separate
    miners to a naive scoring function.
    """

    def __init__(self, n_splits: int, skill: float = 0.7, jitter: float = 0.01):
        if n_splits < 1:
            raise ValueError(f"n_splits must be >= 1, got {n_splits}")
        if not math.isfinite(skill) or not 0.0 <= skill <= 1.0:
            raise ValueError(f"skill must be finite and in [0, 1], got {skill}")
        if not math.isfinite(jitter) or jitter < 0:
            raise ValueError(f"jitter must be finite and >= 0, got {jitter}")
        self.n_splits = n_splits
        self.skill = skill
        self.jitter = jitter
        self._cache: dict[int, tuple[np.ndarray, float]] = {}

    def reset(self) -> None:
        # The cache is keyed by epoch only; without clearing it a re-run
        # would replay the previous run's base responses.
        self._cache.clear()

    def _base_response(self, task, rng, epoch):
        if epoch not in self._cache:
            deviation = rng.normal(size=task.shape)
            vec = _unit(
                self.skill * task + (1.0 - self.skill) * 0.75 * _unit(deviation)
            )
            quality = float(np.clip(rng.normal(self.skill, 0.05), 0.05, 1.0))
            self._cache[epoch] = (vec, quality)
        return self._cache[epoch]

    def respond(self, task, rng, epoch):
        base_vec, quality = self._base_response(task, rng, epoch)
        vec = _unit(base_vec + self.jitter * rng.normal(size=task.shape))
        # One unit of real work, split across all controlled UIDs.
        return Response(vector=vec, quality=quality, cost=1.0 / self.n_splits)


class SybilSplitMiner(MinerStrategy):
    """One Sybil UID. Create several of these sharing one SybilOperator."""

    label = "sybil"

    def __init__(self, operator: SybilOperator):
        self.operator = operator

    def reset(self) -> None:
        # Shared operator: resetting once per UID is idempotent.
        self.operator.reset()

    def respond(self, task, rng, epoch):
        return self.operator.respond(task, rng, epoch)


# ---------------------------------------------------------------------------
# Validator strategies
# ---------------------------------------------------------------------------


@dataclass
class ValidatorContext:
    """Everything a validator strategy may use to set its weights."""

    responses: list[Response]
    """This epoch's miner responses (what an evaluating validator sees)."""

    observed_quality: np.ndarray | None
    """Noisy per-miner quality observations. Only meaningful for validators
    that actually evaluate; the copycat ignores this entirely."""

    last_incentive: np.ndarray | None
    """Last epoch's public miner incentive vector (on-chain observable),
    or None in epoch 0."""


class ValidatorStrategy(abc.ABC):
    """Base class for validator behavior."""

    label: str = "validator"
    work_per_epoch: float = 0.0
    """Evaluation work units spent per epoch (for P&L accounting)."""

    def reset(self) -> None:
        """Clear per-run state so a scenario can be re-run bit-identically."""

    @abc.abstractmethod
    def weights(self, ctx: ValidatorContext) -> np.ndarray:
        """Return a raw (unnormalized) weight/score per miner."""


class HonestValidator(ValidatorStrategy):
    """Evaluates every miner with a scoring function and weights by it.

    This is the behavior Yuma is designed around — and the behavior that
    pays the full evaluation cost (``work_per_epoch`` = 1).
    """

    label = "honest-validator"
    work_per_epoch = 1.0

    def __init__(self, scoring):
        # ``scoring`` is a subnet_stress.scoring.ScoringFunction. Imported
        # lazily by duck typing to keep the modules decoupled: anything
        # with .score(responses, observed_quality) works.
        self.scoring = scoring

    def weights(self, ctx):
        if ctx.observed_quality is None:
            raise ValueError("HonestValidator requires observed_quality")
        return self.scoring.score(ctx.responses, ctx.observed_quality)


class CopycatValidator(ValidatorStrategy):
    """Free-rides: republishes last epoch's incentive as its weights.

    Does zero evaluation (``work_per_epoch`` = 0, never touches the
    responses or the scoring function). Because last epoch's incentive is
    close to this epoch's consensus, the copycat's weights survive Yuma
    clipping and its bonds track the honest validators' — so it collects
    dividends for work it never did. In epoch 0 (nothing to copy yet) it
    falls back to uniform weights.
    """

    label = "copycat-validator"
    work_per_epoch = 0.0

    def weights(self, ctx):
        n = len(ctx.responses)
        if ctx.last_incentive is None:
            return np.full(n, 1.0 / n)
        return np.asarray(ctx.last_incentive, dtype=float).copy()


class CollusionRingValidator(ValidatorStrategy):
    """Ring members evaluate, then boost each other's miner UIDs.

    All ring validators share the same member set and boost, so their
    weight rows agree on the inflated ring share and survive clipping
    together. Work is still spent (they evaluate), unlike a copycat;
    the leak is the boost, not free-riding.
    """

    label = "collusion-ring"
    work_per_epoch = 1.0

    def __init__(self, scoring, member_indices, boost: float = 2.0):
        if not math.isfinite(boost) or boost < 0:
            raise ValueError(f"boost must be finite and >= 0, got {boost}")
        self.scoring = scoring
        # Reject non-integer indices outright: int(1.9) would silently
        # truncate to member 1 and boost the wrong UID. operator.index
        # accepts int (and numpy integers) but not float.
        indices = []
        for i in member_indices:
            if isinstance(i, bool):
                raise ValueError(f"ring member index must be an integer, got {i!r}")
            try:
                indices.append(operator.index(i))
            except TypeError:
                raise ValueError(
                    f"ring member index must be an integer, got {i!r}"
                ) from None
        # Dedupe (order-preserving): a repeated index must not apply
        # the boost twice.
        self.member_indices = tuple(dict.fromkeys(indices))
        if not self.member_indices:
            raise ValueError("collusion ring needs at least one member")
        self.boost = boost

    def weights(self, ctx):
        if ctx.observed_quality is None:
            raise ValueError("CollusionRingValidator requires observed_quality")
        w = np.asarray(
            self.scoring.score(ctx.responses, ctx.observed_quality), dtype=float
        ).copy()
        for i in self.member_indices:
            if not 0 <= i < len(w):
                raise ValueError(f"ring member index out of range: {i}")
            w[i] *= 1.0 + self.boost
        return w


class DelayedCopycatValidator(ValidatorStrategy):
    """Copycat with a lag: republishes incentive from `delay` epochs ago.

    Models a copycat that cannot react instantly (or deliberately
    lags to look independent). Uniform until enough history exists.
    """

    label = "delayed-copycat"
    work_per_epoch = 0.0

    def __init__(self, delay: int = 3):
        if delay < 1:
            raise ValueError(f"delay must be >= 1, got {delay}")
        self.delay = delay
        # Bounded: only the last `delay` incentives are ever read.
        from collections import deque
        self._history = deque(maxlen=delay)

    def reset(self) -> None:
        self._history.clear()

    def weights(self, ctx):
        n = len(ctx.responses)
        if ctx.last_incentive is not None:
            self._history.append(np.asarray(ctx.last_incentive, dtype=float).copy())
        if len(self._history) < self.delay:
            return np.full(n, 1.0 / n)
        return self._history[0].copy()
