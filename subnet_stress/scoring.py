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
    miner's response this epoch. Similarity below
    ``similarity_threshold - band_width`` is treated as natural
    resemblance (honest answers to the same task do resemble each
    other) and is not punished. Inside the graded band the discount
    ramps up quadratically, so there is no cliff an attacker can sit
    just under (similarity 0.79 used to pass untouched while 0.81 was
    punished)::

        start  = threshold - band_width
        excess = clip((max_sim - start) / (1 - start), 0, 1) ** 2
        score  = observed_quality * (1 - penalty * excess)

    With the defaults (threshold 0.8, band 0.1, penalty 0.9), an exact
    duplicate keeps only 10% of its quality score, a 0.79-similar
    near-copy already loses ~8%, and honest responses — similar mainly
    through the shared task — keep nearly all of theirs.

    Known limitation (novelty griefing): the discount is symmetric.
    The scorer sees one epoch of vectors with no trusted provenance,
    so the original author and the copier are discounted alike; a
    Sybil can deliberately near-copy the best honest miner to drag
    that miner's score down. Attributing ownership needs provenance
    the mechanism does not have (commit-reveal, timestamps, identity),
    so this is documented, not silently "fixed" by trusting response
    order, which an attacker could front-run.
    """

    name = "quality+novelty"

    def __init__(self, penalty: float = 0.9, similarity_threshold: float = 0.8,
                 band_width: float = 0.1):
        if not 0.0 <= penalty <= 1.0:
            raise ValueError(f"penalty must be in [0, 1], got {penalty}")
        if not 0.0 <= similarity_threshold < 1.0:
            raise ValueError(
                f"similarity_threshold must be in [0, 1), got {similarity_threshold}"
            )
        if not 0.0 <= band_width <= similarity_threshold:
            raise ValueError(
                f"band_width must be in [0, similarity_threshold], got {band_width}"
            )
        self.penalty = penalty
        self.similarity_threshold = similarity_threshold
        self.band_width = band_width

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
        start = self.similarity_threshold - self.band_width
        excess = np.clip((max_sim - start) / (1.0 - start), 0.0, 1.0) ** 2
        return observed * (1.0 - self.penalty * excess)
