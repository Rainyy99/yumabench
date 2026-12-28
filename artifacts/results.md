# YumaBench measured run artifacts

Generated locally, deterministic seeds. Reproduce with the commands shown.

## Leak report
```
$ python -m subnet_stress --seed 42 --epochs 40
========================================================================
SCENARIO A — naive mechanism (quality-only scoring, no duplicate defense)
epochs=40 seed=42 miners=12 validators=6 kappa=0.5 bonds_penalty=1.0 bonds_alpha=0.1
========================================================================

MINERS — share of miner emission pool vs share of unique quality work
strategy           uids  emission   quality     leak  verdict
sybil                 4     33.7%      6.4%   +27.3%  PROFITS — attack pays
spam                  2      4.6%      4.1%    +0.5%  neutral
honest                6     61.8%     89.5%   -27.8%  underpaid

VALIDATORS — share of validator emission pool vs share of evaluation work
strategy          count dividends      work     leak  verdict
copycat-validator     2     19.8%      0.0%   +19.8%  PROFITS — attack pays
honest-validator      4     80.2%    100.0%   -19.8%  underpaid

FLAGGED: copycat-validator, sybil — attack strategies capturing more emission than their share of useful work.

========================================================================
SCENARIO B — reference mechanism (quality + novelty-penalty scoring)
epochs=40 seed=42 miners=12 validators=6 kappa=0.5 bonds_penalty=1.0 bonds_alpha=0.1
========================================================================

MINERS — share of miner emission pool vs share of unique quality work
strategy           uids  emission   quality     leak  verdict
honest                6     93.9%     89.5%    +4.3%  above work share
sybil                 4      5.4%      6.4%    -1.0%  underpaid
spam                  2      0.8%      4.1%    -3.3%  underpaid

VALIDATORS — share of validator emission pool vs share of evaluation work
strategy          count dividends      work     leak  verdict
copycat-validator     2     19.4%      0.0%   +19.4%  PROFITS — attack pays
honest-validator      4     80.6%    100.0%   -19.4%  underpaid

FLAGGED: copycat-validator — attack strategies capturing more emission than their share of useful work.
```

## Breakpoint sweep
```
$ python -m subnet_stress sweep --tolerance 0.01 --seed 42 --epochs 40
### Breakpoint sweep — quality-only scoring
------------------------------------------------------------------------
VERDICT CARD — Sybil split vs quality-only scoring
axis: identity count (UIDs per operator), weakest -> strongest
tolerance: leak <= 1.0% of the pool | base seed: 42 (point seeds: base + grid index) | epochs: 40
leak at weakest point (2 UIDs): +13.7% (seed 42)
leak at strongest point (16 UIDs): +60.6% (seed 56)
VERDICT: ALREADY LEAKING — leak +13.7% exceeds tolerance already at 2 UIDs
scope: this verdict covers only the attack, grid, seed, and parameters above — a measured margin, not a blanket assurance.
------------------------------------------------------------------------
------------------------------------------------------------------------
VERDICT CARD — Copycat validators vs quality-only scoring
axis: attacker stake share (fraction of total validator stake), weakest -> strongest
tolerance: leak <= 1.0% of the pool | base seed: 42 (point seeds: base + grid index) | epochs: 40
leak at weakest point (0% of stake): +0.0% (seed 42)
leak at strongest point (60% of stake): +61.2% (seed 54)
VERDICT: BREAKS AT 5% of stake — leak +4.9% (seed 43); resistant up to 0% of stake
scope: this verdict covers only the attack, grid, seed, and parameters above — a measured margin, not a blanket assurance.
------------------------------------------------------------------------
------------------------------------------------------------------------
VERDICT CARD — Low-quality spam vs quality-only scoring
axis: cost ratio (spam cost per response / honest cost (fixed budget: lower = more UIDs)), weakest -> strongest
tolerance: leak <= 1.0% of the pool | base seed: 42 (point seeds: base + grid index) | epochs: 40
leak at weakest point (cost ratio 1 (2 UIDs)): +0.5% (seed 42)
leak at strongest point (cost ratio 0.05 (40 UIDs)): +42.7% (seed 46)
VERDICT: BREAKS AT cost ratio 0.5 (4 UIDs) — leak +3.6% (seed 43); resistant up to cost ratio 1 (2 UIDs)
scope: this verdict covers only the attack, grid, seed, and parameters above — a measured margin, not a blanket assurance.
------------------------------------------------------------------------

### Breakpoint sweep — quality+novelty scoring
------------------------------------------------------------------------
VERDICT CARD — Sybil split vs quality+novelty scoring
axis: identity count (UIDs per operator), weakest -> strongest
tolerance: leak <= 1.0% of the pool | base seed: 42 (point seeds: base + grid index) | epochs: 40
leak at weakest point (2 UIDs): -3.9% (seed 42)
leak at strongest point (16 UIDs): +11.7% (seed 56)
VERDICT: BREAKS AT 7 UIDs — leak +2.5% (seed 47); resistant up to 6 UIDs
scope: this verdict covers only the attack, grid, seed, and parameters above — a measured margin, not a blanket assurance.
------------------------------------------------------------------------
------------------------------------------------------------------------
VERDICT CARD — Copycat validators vs quality+novelty scoring
axis: attacker stake share (fraction of total validator stake), weakest -> strongest
tolerance: leak <= 1.0% of the pool | base seed: 42 (point seeds: base + grid index) | epochs: 40
leak at weakest point (0% of stake): +0.0% (seed 42)
leak at strongest point (60% of stake): +61.9% (seed 54)
VERDICT: BREAKS AT 5% of stake — leak +4.8% (seed 43); resistant up to 0% of stake
scope: this verdict covers only the attack, grid, seed, and parameters above — a measured margin, not a blanket assurance.
------------------------------------------------------------------------
------------------------------------------------------------------------
VERDICT CARD — Low-quality spam vs quality+novelty scoring
axis: cost ratio (spam cost per response / honest cost (fixed budget: lower = more UIDs)), weakest -> strongest
tolerance: leak <= 1.0% of the pool | base seed: 42 (point seeds: base + grid index) | epochs: 40
leak at weakest point (cost ratio 1 (2 UIDs)): -3.3% (seed 42)
leak at strongest point (cost ratio 0.05 (40 UIDs)): +6.9% (seed 46)
VERDICT: BREAKS AT cost ratio 0.1 (20 UIDs) — leak +1.7% (seed 45); resistant up to cost ratio 0.25 (8 UIDs)
scope: this verdict covers only the attack, grid, seed, and parameters above — a measured margin, not a blanket assurance.
------------------------------------------------------------------------

```

## SN50 Synth case study
```
$ python -m subnet_stress sn50 --seed 42 --paths 200
SN50 Synth crypto-24h case study (beta=-0.15, code@769abfd8)
seed=42 honest=20 paths=200 (upstream uses 1000; sensitivity in tests)
Sybil duplicates of the best honest ensemble, group share:
  +0 copies: 0.0632
  +1 copies: 0.1188
  +2 copies: 0.1682
  +3 copies: 0.2124
  +4 copies: 0.2521
  +5 copies: 0.2880
  +6 copies: 0.3206
  +7 copies: 0.3504
  +8 copies: 0.3776
missed-miner allocation floor: 0.0361 (worst honest: 0.0368)
honest leaderboard L (bps): 0.00, 0.08, 0.32, 0.42, 0.80, 1.13, 1.27, 1.42, 1.45, 1.56, 1.63, 1.70, 1.77, 1.99, 2.12, 2.12, 2.90, 2.90, 3.47, 3.60
Verdict is a measured margin under these parameters, not a safety claim.
```

## Regression diff
```
$ python -m subnet_stress diff --seed 42 --epochs 40
REGRESSION DIFF quality-only -> quality+novelty (seed=42 epochs=40)
strategy                   emission               leak
honest             61.8%-> 93.9% (+32.1%)  -27.8%-> +4.3% (+32.1%)
spam                4.6%->  0.8% (-3.8%)   +0.5%-> -3.3% (-3.8%)
sybil              33.7%->  5.4% (-28.3%)  +27.3%-> -1.0% (-28.3%)
```
