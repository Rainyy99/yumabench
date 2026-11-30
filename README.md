# subnet-stress — Incentive-Mechanism Stress-Tester for Bittensor Subnets

**Find out whether your subnet's incentive mechanism pays attackers — before mainnet does.**

Subnet designers currently have unit-test mocks and post-hoc explorers, but no way to ask the pre-launch question that decides whether a mechanism survives contact with rational adversaries: *if I plug my scoring function into Yuma consensus and let copycats, Sybil splits, and spammers loose on it, where does the emission actually go?*

`subnet-stress` answers that locally, in seconds, with no chain, no wallet, and no TAO:

- A **faithful pure-Python implementation of Yuma consensus** (stake-weighted median consensus, kappa clipping, bonds penalty, EMA bonds, 41/41/18 emission split), written from the public spec and property-tested against it.
- A **plugin attack library**: honest baselines plus weight-copycat validators, Sybil-split miners, and low-quality spam — each a small class you can extend.
- **Bring your own scoring function**: one method to implement, then watch your exact mechanism get attacked.
- An **emission-leak report**: every strategy's share of the emission pool vs. its share of unique, useful work. Positive leak = the attack pays.

Built for the **Bittensor Global Hackathon 2026, Track 2 (Developer Tools & Infrastructure)**.

## Install

```bash
pip install -e .          # runtime dependency: numpy only
pip install -e ".[dev]"   # adds pytest for the test suite
```

Requires Python ≥ 3.10.

## Quickstart

```bash
python -m subnet_stress
```

This runs the default population (6 honest miners, one Sybil operator behind 4 UIDs, 2 spammers; 4 honest validators holding 80% of stake, 2 copycat validators holding 20%) for 40 epochs — twice: against a naive quality-only scoring function, and against the reference quality+novelty mechanism. Excerpt:

```
MINERS — share of miner emission pool vs share of unique quality work
strategy           uids  emission   quality     leak  verdict
sybil                 4     33.7%      6.4%   +27.3%  PROFITS — attack pays
honest                6     61.8%     89.5%   -27.8%  underpaid
```

Under the naive mechanism the Sybil split captures a third of miner emissions for ~6% of the unique work. Under the defended mechanism its leak collapses below zero — while the copycat-*validator* leak (+19 pp of dividends for zero evaluation work) survives, correctly showing that a miner-side scoring defense cannot fix a validator-side free-riding problem.

## Run the tests

```bash
python -m pytest
```

14 tests: Yuma property tests (consensus vs. the spec's argmax formula, clipping bounds, normalization, cabal resistance, EMA bond convergence, determinism) and end-to-end scenario tests (seed reproducibility, Sybil/copycat leak detection, novelty-penalty efficacy, emission conservation).

## Plug in your own mechanism

**Your scoring function** — one method:

```python
from subnet_stress.scoring import ScoringFunction

class MyScoring(ScoringFunction):
    name = "my-mechanism"
    def score(self, responses, observed_quality):
        # responses: list[Response] (vector, latent quality is NOT visible here —
        # observed_quality is the noisy signal a real validator would have)
        return observed_quality  # -> raw scores; the runner normalizes
```

**Your attack** — subclass `MinerStrategy.respond(task, rng, epoch)` or `ValidatorStrategy.weights(ctx)` in `subnet_stress/strategies.py` style, add agents to a `Scenario`, and call `run_scenario`. See `subnet_stress/sim.py:default_scenario` for a complete example.

**Sweep the consensus itself** — `YumaParams(kappa=..., bonds_penalty=..., bonds_alpha=...)` mirrors the on-chain hyperparameters, so mechanism regression checks ("what changed when we moved kappa?") are a diff between two runs.

## Architecture

| Module | Contents |
|---|---|
| `subnet_stress/yuma.py` | Yuma epoch: consensus, clipping, ranks/incentive, penalized bonds, EMA, dividends, emission split. Spec-cited, pure functions. |
| `subnet_stress/scoring.py` | `ScoringFunction` interface + quality-only (naive) and quality+novelty (reference) implementations. |
| `subnet_stress/strategies.py` | Miner/validator strategy interfaces + honest, copycat-validator, Sybil-split, spam. |
| `subnet_stress/sim.py` | Scenario runner: populations, epochs, ground-truth unique-work accounting, per-strategy summaries. |
| `subnet_stress/report.py` | Plain-text emission-leak report with attack flagging. |

## Honest scope

This is a **simulation of the Yuma mathematics**, not a live chain: no subtensor node, no wallets, no real TAO. Response quality is a latent variable with noisy validator observations, and response vectors are synthetic fingerprints standing in for real response embeddings — the duplication *structure* (copies ≈ identical, independent work ≈ distinct) is modeled, not the semantics. What is *not* simulated-away is the part under test: the consensus aggregation and the emission accounting follow the published spec step for step, and the property tests pin that down. Strategy and scoring classes are deliberately shaped so they can later drive real template neurons on a localnet without redesign (documented stretch goal, not part of the current prototype).

## Status

Phase 1 (hackathon Checkpoint #1): Yuma core, 4 strategies + honest baselines on both sides, 2 scoring functions, CLI report, test suite — complete. See `PROPOSAL-DRAFT.md` for the Checkpoint #1 proposal and roadmap.
