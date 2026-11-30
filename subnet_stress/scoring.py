"""Validator scoring functions — the mechanism under test.

In a real subnet, each validator runs its own scoring function over miner
responses and turns the scores into Yuma weights. The scoring function *is*
the subnet's incentive mechanism at the point where it meets the miners:
Yuma faithfully aggregates whatever the validators feed it, so a scoring
function that cannot tell duplicated work from original work will pay for
duplicates, no matter how sound the consensus layer is.

To test a mechanism, implement :class:`ScoringFunction` (one method) and
hand it to an ``HonestValidator``. Two reference implementations ship here:

* :class:`QualityOnlyScoring` — the naive baseline: weight by observed
  quality alone. It cannot see duplication at all, so Sybil splits and
  spam are paid at face value. Most first-draft subnet mechanisms look
  like this.
* :class:`QualityNoveltyScoring` — quality discounted by duplication:
  a response whose vector is a near-copy of another miner's response
  loses score in proportion to the similarity. This is the reference
  "defended" mechanism the default scenario is tested against.
"""

from __future__ import annotations

import abc

import numpy as np

from .strategies import Response


class ScoringFunction(abc.ABC):
    """Interface: responses + observed quality -> raw scores (>= 0)."""

    name: str = "scoring"

    @abc.abstractmethod
    def score(
        self, responses: list[Response], observed_quality: np.ndarray
    ) -> np.ndarray:
        """Return one raw score per miner (the simulator normalizes)."""


class QualityOnlyScoring(ScoringFunction):
    """Naive baseline: score = observed quality. Blind to duplication."""

    name = "quality-only"

    def score(self, responses, observed_quality):
        return np.clip(np.asarray(observed_quality, dtype=float), 0.0, None)


class QualityNoveltyScoring(ScoringFunction):
    """Quality discounted by near-duplication across miners.

    For each response, find its maximum cosine similarity to any *other*
    miner's response this epoch. Similarity at or below
    ``similarity_threshold`` is treated as natural resemblance (honest
    answers to the same task do resemble each other) and is not punished.
    Above the threshold, the excess similarity scales the score down by
    up to ``penalty``::

        excess = clip((max_sim - threshold) / (1 - threshold), 0, 1)
        score  = observed_quality * (1 - penalty * excess)

    With the defaults (threshold 0.8, penalty 0.9), an exact duplicate
    keeps only 10% of its quality score, while honest responses —
    similar mainly through the shared task — keep nearly all of theirs.
    """

    name = "quality+novelty"

    def __init__(self, penalty: float = 0.9, similarity_threshold: float = 0.8):
        if not 0.0 <= penalty <= 1.0:
            raise ValueError(f"penalty must be in [0, 1], got {penalty}")
        if not 0.0 <= similarity_threshold < 1.0:
            raise ValueError(
                f"similarity_threshold must be in [0, 1), got {similarity_threshold}"
            )
        self.penalty = penalty
        self.similarity_threshold = similarity_threshold

    def score(self, responses, observed_quality):
        observed = np.clip(np.asarray(observed_quality, dtype=float), 0.0, None)
        n = len(responses)
        if n <= 1:
            return observed
        vectors = np.stack([r.vector for r in responses])
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
        sim = vectors @ vectors.T
        np.fill_diagonal(sim, 0.0)
        max_sim = np.clip(sim.max(axis=1), 0.0, 1.0)
        excess = np.clip(
            (max_sim - self.similarity_threshold) / (1.0 - self.similarity_threshold),
            0.0,
            1.0,
        )
        return observed * (1.0 - self.penalty * excess)
