# YumaBench — Incentive-Mechanism Stress-Tester for Bittensor Subnets

**Find out whether your subnet's incentive mechanism pays attackers — before mainnet does.**

Subnet designers currently have unit-test mocks and post-hoc explorers, but no way to ask the pre-launch question that decides whether a mechanism survives contact with rational adversaries: *if I plug my scoring function into Yuma consensus and let copycats, Sybil splits, and spammers loose on it, where does the emission actually go?*

YumaBench answers that locally, in seconds, with no chain, no wallet, and no TAO:

- A **faithful pure-Python implementation of Yuma consensus** (stake-weighted median consensus, kappa clipping, bonds penalty, EMA bonds, 41/41/18 emission split), written from the public spec and property-tested against it.
- A **plugin attack library**: honest baselines plus weight-copycat validators, Sybil-split miners, and low-quality spam — each a small class you can extend.
- **Bring your own scoring function**: one method to implement, then watch your exact mechanism get attacked.
- An **emission-leak report**: every strategy's share of the emission pool vs. its share of unique, useful work. Positive leak = the attack pays.
- A **breakpoint sweep**: each attack is run across a strength grid (identity count, attacker stake share, spam cost ratio) and reduced to a verdict card — *already leaking*, *breaks at X*, or *resistant across the grid*. The verdict is a measured margin under stated seeds and parameters, never a blanket assurance of safety.

Built for the **Bittensor Global Hackathon 2026, Track 2 (Developer Tools & Infrastructure)**.

## Install

Not on PyPI yet; install from a clone:

```bash
git clone https://github.com/Rainyy99/yumabench.git
cd yumabench
python3 -m venv .venv && source .venv/bin/activate
pip install -e .          # runtime dependency: numpy only
pip install -e ".[dev]"   # adds pytest for the test suite
```

Requires Python ≥ 3.10. Tested versions: Python 3.12.3, numpy 2.5.5,
pytest 9.2.0 (also verified locally on numpy 1.26.4); CI covers
Python 3.10-3.12. The `yumabench` console script is equivalent to
`python -m subnet_stress`.

## Quickstart

```bash
python -m subnet_stress
```

For the security verdict, run the breakpoint sweep instead:

```bash
python -m subnet_stress sweep [--tolerance 0.01] [--seed 42] [--epochs 40]
```

Measured on the default population (tolerance: leak ≤ 1% of the pool, base seed 42, 40 epochs):

| Attack | Quality-only scoring | Quality+novelty scoring |
|---|---|---|
| Sybil split | **Already leaking** at 2 UIDs (+13.7%) | Breaks at 7 UIDs (resistant to 6) |
| Copycat validators | Breaks at 5% of stake | Breaks at 5% of stake |
| Low-quality spam | Breaks at cost ratio 0.5 (4 UIDs) | Breaks at cost ratio 0.1 (20 UIDs) |

Read it as a margin, not a proof: the novelty defense moves the Sybil breakpoint from 2 to 7 identities and the spam breakpoint from 4 to 20 UIDs, and does nothing against copycat validators — a miner-side defense cannot fix a validator-side free-riding problem, and the card says so.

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

48 tests: Yuma property tests (consensus vs. the spec's argmax formula, clipping bounds, normalization, cabal resistance, EMA bond convergence, determinism), end-to-end scenario tests (seed reproducibility, Sybil/copycat leak detection, novelty-penalty efficacy, emission conservation), and sweep tests (grid determinism, verdict classification, breakpoint boundaries).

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
| `subnet_stress/strategies.py` | Miner/validator strategy interfaces + honest, copycat-validator, delayed-copycat, collusion-ring, Sybil-split, spam. |
| `subnet_stress/sim.py` | Scenario runner: populations, epochs, ground-truth unique-work accounting, per-strategy summaries. |
| `subnet_stress/report.py` | Plain-text emission-leak report with attack flagging. |
| `subnet_stress/sweep.py` | Breakpoint sweep: attack-strength grids, leak curves, verdict cards. |
| `subnet_stress/diffing.py` | Mechanism regression diffing: per-strategy emission/leak deltas between two runs. |
| `subnet_stress/case_studies/sn50_synth.py` | SN50 Synth crypto-24h scoring ported from source code. |

## Known limitations

- **Novelty griefing:** the novelty discount is symmetric — original
  author and near-copier are discounted alike, so a Sybil can
  near-copy the best honest miner to drag that miner down. Fixing
  attribution needs provenance (commit-reveal, timestamps, identity)
  the scorer does not have; trusting response order would be
  front-runnable, so this is documented, not papered over.
- **Similarity geometry is modeled, not measured:** honest cosine
  similarity in the synthetic population sits well below the graded
  band (0.7–0.8); real embeddings may resemble each other more, so
  the threshold needs recalibration per subnet.
- **Leak is not P&L:** leak ignores attacker costs beyond the spam
  axis's fixed budget, so a leaking attack can still lose money and
  a profitable one can look neutral.

## Honest scope

This is a **simulation of the Yuma mathematics**, not a live chain: no subtensor node, no wallets, no real TAO. Response quality is a latent variable with noisy validator observations, and response vectors are synthetic fingerprints standing in for real response embeddings — the duplication *structure* (copies ≈ identical, independent work ≈ distinct) is modeled, not the semantics. What is *not* simulated-away is the part under test: the consensus aggregation and the emission accounting follow the published spec step for step, and the property tests pin that down. Strategy and scoring classes are deliberately shaped so they can later drive real template neurons on a localnet without redesign (documented stretch goal, not part of the current prototype).

## Status

Checkpoint #1: Yuma core, 4 strategies + honest baselines on both sides, 2 scoring functions, CLI report, test suite — complete. See `PROPOSAL.md` for the Checkpoint #1 proposal document.

Checkpoint #2 (working prototype): breakpoint sweep with verdict cards, SN50 Synth case study, 48/48 tests passing, CLI packaged (`python -m subnet_stress`, `sweep`, `sn50`, `diff`, `--help`). Measured run artifacts for judges: `artifacts/results.md`.

## Real-subnet case study: SN50 Synth (crypto-24h)

```bash
python -m subnet_stress sn50 [--seed 42] [--paths 200]
```

The SN50 Synth scoring pipeline ported from source code at commit
`769abfd8` (MIT): ensemble CRPS in bps, 10x-median outlier cap, p95
fill for missed miners from uncapped valid scores, subtract-best,
rolling leaderboard, allocation `exp(-0.15 * L)`. The upstream README
still describes a p90 cap the code removed; the port follows the code
and the tests pin the difference. Scope: crypto-24h only, single
asset, local synthetic ground truth, no chain or price API. The
report shows the Sybil duplicate-mass curve and the missed-miner
allocation floor as measured margins under stated parameters, never
as a safety claim.

## Plugin example

```bash
python examples/custom_scoring.py
```

One `ScoringFunction` subclass, run end to end against the default
attack population.

License: MIT (see `LICENSE`).

## More attacks and regression diffing

`CollusionRingValidator`: ring validators evaluate, then multiply
member miner weights by `1 + boost`. The default `boost=2.0` therefore
means member weights are **3x**, not 2x.
`DelayedCopycatValidator`: copycat lagging N epochs; its incentive
history is bounded to the last `delay` entries, so memory does not
grow with run length.

Mechanism regression diffing:

```bash
python -m subnet_stress diff --seed 42 --epochs 40
```

Honest scope of the CLI: `diff` compares the two built-in reference
mechanisms (quality-only vs quality+novelty) on the same population
and seed. It is not a generic plugin diff; for custom mechanisms use
`diff_results(run_scenario(...), run_scenario(...))` from
`subnet_stress.diffing`. Measured numbers in `artifacts/results.md`.
