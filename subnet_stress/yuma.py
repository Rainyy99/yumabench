"""Yuma consensus, implemented from the public Bittensor spec.

This is a faithful, pure-Python (NumPy) implementation of one Yuma epoch —
the on-chain algorithm that turns a matrix of validator weights into miner
incentives and validator dividends. It is the consensus core of the
stress-tester: strategies and scoring functions plug in *around* it, the math
here follows the spec.

Spec source (official Bittensor developer docs, "Yuma Consensus"):
    https://github.com/latent-to/developer-docs/blob/HEAD/docs/learn/yuma-consensus.md
Corroborated against the Subtensor consensus description at
    https://www.bittensor.com/docs/internals/consensus

Notation follows the docs: validators ``i`` in V, miners ``j`` in M,
``W_ij`` = validator i's weight on miner j (each validator's row is
normalized to sum to 1), ``S_i`` = validator i's normalized stake.

One epoch, step by step:

1. **Prerank** (pre-clip aggregate, kept for trust diagnostics)::

       P_j = sum_i S_i * W_ij

2. **Consensus weight** per miner — the maximum weight level supported by
   at least a fraction ``kappa`` of total stake (a stake-weighted median)::

       Wbar_j = argmax_w { sum_i S_i * [W_ij >= w] >= kappa }

   ``kappa`` is a subnet hyperparameter, default 0.5 on-chain.

3. **Clipping** — no validator's weight counts above consensus::

       Wbar_ij = min(W_ij, Wbar_j)

4. **Rank and miner incentive** — stake-weighted sum of clipped weights,
   normalized. ``incentive`` is each miner's share of the miner emission
   pool::

       R_j = sum_i S_i * Wbar_ij
       I_j = R_j / sum_k R_k

5. **Penalized bond weights** — weight above consensus is blended back
   toward the clipped value by the bonds-penalty factor ``beta``::

       W~_ij = (1 - beta) * W_ij + beta * Wbar_ij

   For ``W_ij <= Wbar_j`` this reduces to ``W_ij`` (the clipped value *is*
   ``W_ij``), so the penalty bites only on the out-of-consensus excess.

6. **Instant bonds** — validator i's share of miner j's bond column::

       dB_ij = S_i * W~_ij / sum_k S_k * W~_kj

7. **EMA bonds** — bonds are smoothed across epochs so consistent,
   early, consensus-aligned evaluation is rewarded::

       B_ij(t) = alpha * dB_ij + (1 - alpha) * B_ij(t-1)

   On-chain this smoothing is the ``bonds_moving_avg`` hyperparameter
   (default 0.9 in fixed point), i.e. ``alpha = 1 - 0.9 = 0.1`` here.

8. **Validator dividends** — each validator's bonds weighted by the miners'
   incentives, normalized to a share of the validator emission pool::

       V_i = sum_j B_ij * I_j        (then normalized to sum to 1)

9. **Emission split** — of each epoch's total emission, 41% goes to miners
   (by incentive), 41% to validators (by dividends), 18% to the subnet
   owner. These fractions are the documented on-chain split.

Modeling decisions where the spec leaves room (documented, all parameters
are configurable in :class:`YumaParams`):

* ``beta`` (``bonds_penalty``) is a per-subnet hyperparameter; the docs give
  no universal default. We default to 1.0 — bond weight fully clipped to
  consensus — the value most commonly configured on-chain.
* Bonds start at zero in epoch 0 (as on-chain for a fresh subnet), so early
  dividends are small and build as the EMA accumulates.
* If total rank is zero (no validator weighted anyone), incentive and
  dividends are returned as zeros instead of dividing by zero; the caller
  decides what an empty epoch means.

Everything here is a pure function of its inputs: no RNG, no global state.
Given the same ``(W, S, bonds_prev)`` the result is bit-identical.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Documented on-chain emission split (miner / validator / subnet owner).
MINER_EMISSION_SHARE = 0.41
VALIDATOR_EMISSION_SHARE = 0.41
OWNER_EMISSION_SHARE = 0.18


@dataclass(frozen=True)
class YumaParams:
    """Hyperparameters of one Yuma epoch (names follow the spec/docs)."""

    kappa: float = 0.5
    """Consensus threshold: fraction of stake that must support a weight
    level for it to count as consensus. On-chain default 0.5."""

    bonds_penalty: float = 1.0
    """Beta: how strongly out-of-consensus weight is penalized in bonds.
    0 = no penalty (bond weight = raw weight), 1 = fully clipped."""

    bonds_alpha: float = 0.1
    """EMA weight given to the newest instant bond. Mirrors the on-chain
    ``bonds_moving_avg`` default of 0.9 (alpha = 1 - 0.9)."""

    def __post_init__(self) -> None:
        if not 0.0 <= self.kappa <= 1.0:
            raise ValueError(f"kappa must be in [0, 1], got {self.kappa}")
        if not 0.0 <= self.bonds_penalty <= 1.0:
            raise ValueError(
                f"bonds_penalty must be in [0, 1], got {self.bonds_penalty}"
            )
        if not 0.0 <= self.bonds_alpha <= 1.0:
            raise ValueError(
                f"bonds_alpha must be in [0, 1], got {self.bonds_alpha}"
            )


@dataclass
class YumaResult:
    """Full output of one Yuma epoch (all arrays are float64 NumPy)."""

    consensus: np.ndarray
    """(n_miners,) consensus weight Wbar_j per miner."""

    clipped_weights: np.ndarray
    """(n_validators, n_miners) weights after clipping, Wbar_ij."""

    prerank: np.ndarray
    """(n_miners,) pre-clip stake-weighted aggregate P_j."""

    rank: np.ndarray
    """(n_miners,) post-clip stake-weighted aggregate R_j."""

    incentive: np.ndarray
    """(n_miners,) miner shares of the miner emission pool; sums to 1
    (or all-zero if total rank was 0)."""

    bond_weights: np.ndarray
    """(n_validators, n_miners) penalized weights W~_ij used for bonds."""

    instant_bonds: np.ndarray
    """(n_validators, n_miners) this epoch's instant bonds dB_ij; each
    miner column sums to 1 where any bond weight exists."""

    bonds: np.ndarray
    """(n_validators, n_miners) EMA-smoothed bonds B_ij after this epoch."""

    dividends: np.ndarray
    """(n_validators,) validator shares of the validator emission pool;
    sums to 1 (or all-zero if no bonds/incentive exist yet)."""

    miner_emission: np.ndarray
    """(n_miners,) absolute emission paid to miners this epoch."""

    validator_emission: np.ndarray
    """(n_validators,) absolute emission paid to validators this epoch."""

    owner_emission: float
    """Absolute emission paid to the subnet owner this epoch."""


def consensus_weights(W: np.ndarray, S: np.ndarray, kappa: float) -> np.ndarray:
    """Stake-weighted consensus weight per miner (spec step 2).

    For each miner j, walk validators from most-generous to least,
    accumulating stake; the consensus weight is the weight at which the
    accumulated stake first reaches ``kappa``. Equivalently the largest
    ``w`` such that validators holding >= ``kappa`` of stake set
    ``W_ij >= w``.

    Assumes ``S`` is normalized (sums to 1). Pure and deterministic:
    ties in weight are broken by validator index (stable sort), which does
    not affect the returned weight value.
    """
    W = np.asarray(W, dtype=float)
    S = np.asarray(S, dtype=float)
    n_validators, n_miners = W.shape
    consensus = np.zeros(n_miners, dtype=float)
    for j in range(n_miners):
        col = W[:, j]
        order = np.argsort(-col, kind="stable")
        cum_stake = np.cumsum(S[order])
        idx = int(np.searchsorted(cum_stake, kappa, side="left"))
        if idx >= n_validators:  # kappa above total stake: take the minimum
            idx = n_validators - 1
        consensus[j] = col[order[idx]]
    return consensus


def _normalize_rows(W: np.ndarray) -> np.ndarray:
    """Row-normalize a weight matrix; all-zero rows stay all-zero."""
    totals = W.sum(axis=1, keepdims=True)
    return np.divide(W, totals, out=np.zeros_like(W), where=totals > 0)


def yuma_epoch(
    W: np.ndarray,
    S: np.ndarray,
    params: YumaParams | None = None,
    bonds_prev: np.ndarray | None = None,
    total_emission: float = 1.0,
) -> YumaResult:
    """Run one Yuma epoch.

    Parameters
    ----------
    W:
        (n_validators, n_miners) weight matrix. Rows are re-normalized
        defensively (on-chain, weights are stored normalized); all-zero
        rows stay zero.
    S:
        (n_validators,) validator stakes; normalized internally.
    params:
        Yuma hyperparameters; defaults to :class:`YumaParams` defaults.
    bonds_prev:
        (n_validators, n_miners) EMA bonds carried from the previous
        epoch; zeros (fresh subnet) if omitted.
    total_emission:
        Total emission units for this epoch, split 41/41/18.

    Raises
    ------
    ValueError
        On shape mismatch, negative or non-finite entries, or zero total
        stake.
    """
    if params is None:
        params = YumaParams()
    W = np.asarray(W, dtype=float)
    S = np.asarray(S, dtype=float)

    if W.ndim != 2:
        raise ValueError(f"W must be 2-D, got shape {W.shape}")
    n_validators, n_miners = W.shape
    if S.shape != (n_validators,):
        raise ValueError(f"S must have shape ({n_validators},), got {S.shape}")
    if not (np.all(np.isfinite(W)) and np.all(np.isfinite(S))):
        raise ValueError("W and S must contain only finite values")
    if np.any(W < 0) or np.any(S < 0):
        raise ValueError("W and S must be non-negative")
    stake_total = float(S.sum())
    if stake_total <= 0:
        raise ValueError("total validator stake must be positive")
    if bonds_prev is not None:
        bonds_prev = np.asarray(bonds_prev, dtype=float)
        if bonds_prev.shape != W.shape:
            raise ValueError(
                f"bonds_prev must have shape {W.shape}, got {bonds_prev.shape}"
            )
        if not np.all(np.isfinite(bonds_prev)) or np.any(bonds_prev < 0):
            raise ValueError("bonds_prev must contain only finite, non-negative values")
    if not np.isfinite(total_emission) or total_emission < 0:
        raise ValueError(
            f"total_emission must be finite and >= 0, got {total_emission}"
        )

    S = S / stake_total
    W = _normalize_rows(W)

    # Step 1: prerank (pre-clip aggregate).
    prerank = S @ W

    # Steps 2-3: consensus + clipping.
    consensus = consensus_weights(W, S, params.kappa)
    clipped = np.minimum(W, consensus)

    # Step 4: rank -> incentive.
    rank = S @ clipped
    total_rank = float(rank.sum())
    incentive = rank / total_rank if total_rank > 0 else np.zeros(n_miners)

    # Step 5: penalized bond weights.
    bond_weights = (1.0 - params.bonds_penalty) * W + params.bonds_penalty * clipped

    # Step 6: instant bonds (per-miner columns normalized over validators).
    denom = S @ bond_weights  # (n_miners,)
    instant_bonds = np.divide(
        S[:, None] * bond_weights,
        denom,
        out=np.zeros_like(bond_weights),
        where=denom > 0,
    )

    # Step 7: EMA bonds.
    if bonds_prev is None:
        bonds_prev = np.zeros_like(instant_bonds)
    alpha = params.bonds_alpha
    bonds = alpha * instant_bonds + (1.0 - alpha) * bonds_prev

    # Step 8: dividends from bonds x incentive, normalized to shares.
    raw_dividends = bonds @ incentive
    total_dividends = float(raw_dividends.sum())
    dividends = (
        raw_dividends / total_dividends
        if total_dividends > 0
        else np.zeros(n_validators)
    )

    # Step 9: emission split 41 / 41 / 18.
    return YumaResult(
        consensus=consensus,
        clipped_weights=clipped,
        prerank=prerank,
        rank=rank,
        incentive=incentive,
        bond_weights=bond_weights,
        instant_bonds=instant_bonds,
        bonds=bonds,
        dividends=dividends,
        miner_emission=MINER_EMISSION_SHARE * total_emission * incentive,
        validator_emission=VALIDATOR_EMISSION_SHARE * total_emission * dividends,
        owner_emission=OWNER_EMISSION_SHARE * total_emission,
    )
