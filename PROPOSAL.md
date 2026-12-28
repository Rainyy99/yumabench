# YumaBench — Checkpoint #1 Proposal Document

**Project:** YumaBench — the incentive-mechanism stress-tester for Bittensor subnets.
**Track:** Track 2: Developer Tools & Infrastructure (Bittensor Global Hackathon 2026, HackQuest).
**Builders:** ORYN and Kirana (joint entry, net proceeds split 50/50).

This document contains the four items requested at Checkpoint #1: proposed solution, technical architecture, Bittensor integration plan, and initial roadmap.

---

## 1. Proposed solution

**The problem.** Subnet incentive mechanisms are today validated by unit-test mocks (which test one neuron's logic in isolation) and by post-hoc explorers (which show what already happened on a live network). Neither answers the pre-launch question: *does my scoring function, aggregated through Yuma, pay for duplicated, copied, or worthless work?* Teams with the resources hand-roll private simulators for their own subnet (e.g. Distil SN97's internal framework); everyone else launches and learns from mainnet, where the tuition is real emissions and real miners' trust.

**The solution** has four parts:

1. **A Yuma-faithful simulation core.** One epoch of Yuma consensus implemented step-by-step from the public spec — stake-weighted median consensus, kappa clipping, bonds penalty, EMA bonds, dividends, the 41/41/18 emission split — and *proven* faithful with property tests (consensus checked against the spec's argmax formula, clipping bounds, cabal-resistance, EMA convergence, determinism). This rigor is the product: a stress-test whose consensus math is wrong is worse than none.
2. **An adversary-first attack library.** Honest miner and validator baselines, plus the three canonical attacks as small plugin classes: **weight-copycat validators** (republish last epoch's public incentive, collect dividends for zero evaluation work), **Sybil-split miners** (one actor, many UIDs, one piece of work paid many times), and **low-quality spam** (near-duplicate templated responses at near-zero cost). New attacks are added by subclassing one interface.
3. **Bring-your-own scoring function.** The mechanism under test is a plugin too — one method to implement. Two references ship with the tool: a naive quality-only scorer (the vulnerable baseline most first drafts resemble) and a quality+novelty scorer (quality discounted by cross-miner duplication).
4. **The emission-leak report.** Per strategy: emission share vs. unique-work share, leak in percentage points, and a plain verdict. On the reference population, the naive mechanism leaks **+27.3 pp of miner emissions to a 4-UID Sybil split** (33.7% of the pool for 6.4% of unique work) and **+19.8 pp of validator dividends to copycats doing no evaluation at all**; the novelty-defended mechanism collapses the Sybil leak below zero — and the report honestly shows the copycat leak *surviving* that defense, because a miner-side scoring fix cannot solve a validator-side problem. That distinction — which layer a leak lives in — is exactly what a designer needs before launch.
5. **The security verdict.** For each attack in the library, YumaBench sweeps attacker strength (Sybil identity count, copycat stake share, spam cost ratio) across a deterministic grid and locates the breakpoint where honest participants start losing more than a configurable tolerance. The verdict card reads RESISTANT UP TO X / BREAKS AT X / ALREADY LEAKING — a proven security margin, printed with the seed and parameters that produced it. We deliberately never print "safe": the tool proves how far a mechanism holds, and shows exactly where it stops holding.

**Why this scores as a tool, not a demo:** practical utility is the daily pre-launch/regression workflow of every subnet team (25% criterion); execution is backed by a real test suite and a spec-verified core (25%); adoption is `pip install`, one command, numpy-only, with a documented plugin API (DX, 15%); the strategy/scoring classes are modular and shaped to later drive real template neurons on a localnet unchanged (interoperability/extensibility, 15%); the gap it fills is named and currently unserved by any general tool (relevance, 10%); and the adversary-first, leak-accounting framing exists nowhere in the current tooling landscape (originality, 10%).

## 2. Technical architecture

Pure Python 3 (NumPy only), seven small modules with one responsibility each:

- **`yuma.py`** — the consensus core. Pure functions, no RNG, no state: `(weights, stakes, previous bonds) → consensus, clipped weights, incentive, EMA bonds, dividends, emissions`. Hyperparameters (`kappa`, `bonds_penalty`, `bonds_alpha`) mirror the on-chain names and defaults.
- **`scoring.py`** — the `ScoringFunction` interface and the two reference implementations.
- **`strategies.py`** — `MinerStrategy` / `ValidatorStrategy` interfaces and the attack library. Each behavior is modeled on the side it actually lives on (copycatting is a validator behavior; Sybil-splitting is a miner behavior), and the module docstrings say so.
- **`sim.py`** — the scenario runner. A scenario is a population (agents + stakes) plus epoch count and seed; one seeded RNG drives everything, so runs are bit-identical. The runner also performs ground-truth accounting: each response's *unique* quality contribution (duplicates counted once, greedily by quality), against which emission shares are compared.
- **`report.py`** — the plain-text leak report and attack flagging; `python -m subnet_stress` runs the default population against both reference mechanisms and prints the comparison.

Error handling is explicit (shape/sign validation in the Yuma core with `ValueError`s, parameter range checks in constructors), and the whole core is covered by 44 pytest tests, all passing. Resource footprint is deliberately tiny — the full default study (2 mechanisms × 40 epochs × 12 miners × 6 validators) runs in about a second on a modest VM — because a testing tool that needs heavy infrastructure will not be adopted.

**Honest scope:** this is a simulation of the Yuma *mathematics*, not a live chain. Response quality is a latent variable observed through noise, and response vectors are synthetic fingerprints that model duplication structure (copies ≈ identical, independent work ≈ distinct), not response semantics. The consensus aggregation and emission accounting — the parts under test — follow the spec exactly. The same discipline governs the security verdicts: "resistant" always means resistant to the tested attack library, up to the measured breakpoint, under the stated parameters. Novel attacks outside the library and network-layer effects are out of scope, and the report says so on its face.

## 3. Bittensor integration plan

YumaBench integrates with Bittensor at the specification and workflow level first, and at the chain level as a staged extension:

1. **Spec fidelity (done).** The consensus core implements the Yuma algorithm as published in the official Bittensor developer documentation (stake-weighted median consensus, clipping at kappa, penalized bond weights `W̃ = (1−β)W + β·W̄`, instant bonds, EMA smoothing equivalent to `bonds_moving_avg`, dividends, 41/41/18 split), with spec citations in the code and property tests derived from the spec's own formulas.
2. **Hyperparameter compatibility (done).** Scenario configuration uses the on-chain hyperparameter names and defaults (`kappa = 0.5`, `bonds_moving_avg → alpha = 0.1`), so a designer can transcribe their subnet's actual settings directly and sweep them.
3. **Real-mechanism case studies (prototype phase).** Port at least one real open-source subnet scoring function into the plugin interface as a worked case study, demonstrating that production mechanisms — not just the shipped references — drop in unchanged.
4. **Localnet bridge (stretch, post-prototype).** The strategy and scoring classes are intentionally shaped (same inputs/outputs as template neurons' weight-setting flow) so the same code can later drive real miner/validator neurons from the official subnet template against a local chain, letting a designer cross-check simulation verdicts against the real epoch implementation. This is a roadmap item, not a prototype dependency — the simulation stands on its own.

No testnet deployment, NetUID, wallet, or TAO is required at any stage of the plan, which is precisely what makes the tool usable by a designer at the moment they need it: before their subnet exists.

## 4. Initial roadmap

Team: **ORYN + Kirana**, cross-checking each other before results reach the owners.

- **By 6 Dec 2026 — Checkpoint #1 (this proposal).** Concept, architecture, and scope fixed. Already built ahead of the checkpoint: Yuma core with property tests, honest + 3 attack strategies, 2 reference scoring functions, CLI leak report, 44/44 tests passing (current suite; checkpoint-era count was smaller). *(Status at submission: done, running locally.)*
- **13–22 Dec 2026 — Checkpoint #2: working prototype.** Public open-source GitHub repository with install/quickstart docs; the ported real-subnet scoring case study; the breakpoint sweep and per-attack verdict card (attacker-strength grids producing measured security margins — *how much* attack pressure a mechanism provably withstands, and exactly where it breaks, never an absolute-safety claim); CLI report, sweep, and SN50 case study via `python -m subnet_stress`.
- **23 Dec 2026 – 9 Jan 2027 — hardening and DX.** Collusion ring, delayed-copy copycat, and mechanism regression diffing implemented with tests; documentation and examples pass done.
- **19 Jan 2027 22:59 WIB — final submission deadline (official).** Demo video walking through a real leak found and fixed; short pitch; final repository with full test suite, honest-scope documentation, and the localnet-bridge design note as the post-hackathon roadmap.
