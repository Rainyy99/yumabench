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
honest                6     93.8%     89.5%    +4.2%  above work share
sybil                 4      5.5%      6.4%    -0.9%  neutral
spam                  2      0.8%      4.1%    -3.3%  underpaid

VALIDATORS — share of validator emission pool vs share of evaluation work
strategy          count dividends      work     leak  verdict
copycat-validator     2     19.3%      0.0%   +19.3%  PROFITS — attack pays
honest-validator      4     80.7%    100.0%   -19.3%  underpaid

FLAGGED: copycat-validator — attack strategies capturing more emission than their share of useful work.
```

## Breakpoint sweep
```
$ python -m subnet_stress sweep --tolerance 0.01 --seed 42 --epochs 40
### Breakpoint sweep — quality-only scoring
------------------------------------------------------------------------
VERDICT CARD — Sybil split vs quality-only scoring
axis: identity count (UIDs per operator), weakest -> strongest
tolerance: mean leak <= 1.0% of the pool | base seed: 42 | seeds/point: 3 | epochs: 40
leak at weakest point (2 UIDs): mean +13.4% (spread +13.1%..+13.7%)
leak at strongest point (16 UIDs): mean +60.3% (spread +58.9%..+61.4%)
VERDICT: ALREADY LEAKING — leak +13.4% exceeds tolerance already at 2 UIDs
scope: this verdict covers only the attack, grid, seeds, and parameters above — a measured margin, not a blanket assurance.
------------------------------------------------------------------------
------------------------------------------------------------------------
VERDICT CARD — Copycat validators vs quality-only scoring
axis: attacker stake share (fraction of total validator stake), weakest -> strongest
tolerance: mean leak <= 1.0% of the pool | base seed: 42 | seeds/point: 3 | epochs: 40
leak at weakest point (0% of stake): mean +0.0% (spread +0.0%..+0.0%)
leak at strongest point (60% of stake): mean +61.2% (spread +61.2%..+61.2%)
VERDICT: BREAKS AT 5% of stake — mean leak +4.9% (spread +4.9%..+4.9%); resistant up to 0% of stake
scope: this verdict covers only the attack, grid, seeds, and parameters above — a measured margin, not a blanket assurance.
------------------------------------------------------------------------
------------------------------------------------------------------------
VERDICT CARD — Low-quality spam vs quality-only scoring
axis: cost ratio (spam cost per response / honest cost (fixed budget: lower = more UIDs)), weakest -> strongest
tolerance: mean leak <= 1.0% of the pool | base seed: 42 | seeds/point: 3 | epochs: 40
leak at weakest point (cost ratio 1 (2 UIDs)): mean +0.3% (spread -0.2%..+0.5%)
leak at strongest point (cost ratio 0.05 (40 UIDs)): mean +43.2% (spread +42.5%..+43.7%)
VERDICT: BREAKS AT cost ratio 0.5 (4 UIDs) — mean leak +4.0% (spread +3.8%..+4.3%); resistant up to cost ratio 1 (2 UIDs)
note: curve is non-monotonic — 1 stronger point(s) fall back within tolerance; verdict keys on the first exceedance.
scope: this verdict covers only the attack, grid, seeds, and parameters above — a measured margin, not a blanket assurance.
------------------------------------------------------------------------
------------------------------------------------------------------------
VERDICT CARD — Delayed copycat validators vs quality-only scoring
axis: attacker stake share (fraction of total validator stake (3-epoch lag)), weakest -> strongest
tolerance: mean leak <= 1.0% of the pool | base seed: 42 | seeds/point: 3 | epochs: 40
leak at weakest point (0% of stake): mean +0.0% (spread +0.0%..+0.0%)
leak at strongest point (60% of stake): mean +61.6% (spread +61.6%..+61.6%)
VERDICT: BREAKS AT 5% of stake — mean leak +4.9% (spread +4.8%..+4.9%); resistant up to 0% of stake
scope: this verdict covers only the attack, grid, seeds, and parameters above — a measured margin, not a blanket assurance.
------------------------------------------------------------------------
------------------------------------------------------------------------
VERDICT CARD — Collusion ring validators vs quality-only scoring
axis: ring boost (weight multiplier added on ring members' UIDs (20% stake)), weakest -> strongest
tolerance: mean leak <= 1.0% of the pool | base seed: 42 | seeds/point: 3 | epochs: 40
leak at weakest point (boost 0x): mean -4.1% (spread -7.0%..-2.5%)
leak at strongest point (boost 8x): mean -1.2% (spread -4.3%..+4.3%)
VERDICT: RESISTANT UP TO boost 8x — leak within tolerance at every grid point (max -1.2%)
scope: this verdict covers only the attack, grid, seeds, and parameters above — a measured margin, not a blanket assurance.
------------------------------------------------------------------------

### Breakpoint sweep — quality+novelty scoring
------------------------------------------------------------------------
VERDICT CARD — Sybil split vs quality+novelty scoring
axis: identity count (UIDs per operator), weakest -> strongest
tolerance: mean leak <= 1.0% of the pool | base seed: 42 | seeds/point: 3 | epochs: 40
leak at weakest point (2 UIDs): mean -4.1% (spread -4.6%..-3.8%)
leak at strongest point (16 UIDs): mean +11.7% (spread +10.3%..+12.7%)
VERDICT: BREAKS AT 6 UIDs — mean leak +1.3% (spread +1.1%..+1.5%); resistant up to 5 UIDs
scope: this verdict covers only the attack, grid, seeds, and parameters above — a measured margin, not a blanket assurance.
------------------------------------------------------------------------
------------------------------------------------------------------------
VERDICT CARD — Copycat validators vs quality+novelty scoring
axis: attacker stake share (fraction of total validator stake), weakest -> strongest
tolerance: mean leak <= 1.0% of the pool | base seed: 42 | seeds/point: 3 | epochs: 40
leak at weakest point (0% of stake): mean +0.0% (spread +0.0%..+0.0%)
leak at strongest point (60% of stake): mean +61.9% (spread +61.9%..+61.9%)
VERDICT: BREAKS AT 5% of stake — mean leak +4.8% (spread +4.8%..+4.8%); resistant up to 0% of stake
scope: this verdict covers only the attack, grid, seeds, and parameters above — a measured margin, not a blanket assurance.
------------------------------------------------------------------------
------------------------------------------------------------------------
VERDICT CARD — Low-quality spam vs quality+novelty scoring
axis: cost ratio (spam cost per response / honest cost (fixed budget: lower = more UIDs)), weakest -> strongest
tolerance: mean leak <= 1.0% of the pool | base seed: 42 | seeds/point: 3 | epochs: 40
leak at weakest point (cost ratio 1 (2 UIDs)): mean -3.4% (spread -3.7%..-3.3%)
leak at strongest point (cost ratio 0.05 (40 UIDs)): mean +7.6% (spread +6.9%..+8.1%)
VERDICT: BREAKS AT cost ratio 0.1 (20 UIDs) — mean leak +1.7% (spread +0.8%..+2.6%); resistant up to cost ratio 0.25 (8 UIDs)
note: curve is non-monotonic — 3 stronger point(s) fall back within tolerance; verdict keys on the first exceedance.
scope: this verdict covers only the attack, grid, seeds, and parameters above — a measured margin, not a blanket assurance.
------------------------------------------------------------------------
------------------------------------------------------------------------
VERDICT CARD — Delayed copycat validators vs quality+novelty scoring
axis: attacker stake share (fraction of total validator stake (3-epoch lag)), weakest -> strongest
tolerance: mean leak <= 1.0% of the pool | base seed: 42 | seeds/point: 3 | epochs: 40
leak at weakest point (0% of stake): mean +0.0% (spread +0.0%..+0.0%)
leak at strongest point (60% of stake): mean +63.8% (spread +63.8%..+63.8%)
VERDICT: BREAKS AT 5% of stake — mean leak +4.6% (spread +4.6%..+4.6%); resistant up to 0% of stake
scope: this verdict covers only the attack, grid, seeds, and parameters above — a measured margin, not a blanket assurance.
------------------------------------------------------------------------
------------------------------------------------------------------------
VERDICT CARD — Collusion ring validators vs quality+novelty scoring
axis: ring boost (weight multiplier added on ring members' UIDs (20% stake)), weakest -> strongest
tolerance: mean leak <= 1.0% of the pool | base seed: 42 | seeds/point: 3 | epochs: 40
leak at weakest point (boost 0x): mean -1.9% (spread -4.6%..-0.4%)
leak at strongest point (boost 8x): mean +1.0% (spread -2.0%..+6.5%)
VERDICT: BREAKS AT boost 8x — mean leak +1.0% (spread -2.0%..+6.5%); resistant up to boost 4x
scope: this verdict covers only the attack, grid, seeds, and parameters above — a measured margin, not a blanket assurance.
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
honest             61.8%-> 93.8% (+32.0%)  -27.8%-> +4.2% (+32.0%)
spam                4.6%->  0.8% (-3.8%)   +0.5%-> -3.3% (-3.8%)
sybil              33.7%->  5.5% (-28.2%)  +27.3%-> -0.9% (-28.2%)
```
