# V7 Large — Extended Training Experiment

## Research question

Does increasing training from 30 to 45 epochs improve
validation ranking accuracy?

## Setup

Four independent 16-GPU experiments:

- Price only, seed 42
- Price + FinBERT news, seed 42
- Price only, seed 123
- Price + FinBERT news, seed 123

Each experiment used the same V7 Large configuration
as the original 30-epoch experiments.

Training was extended to 45 epochs. Checkpoint selection
used maximum 2022 validation daily Spearman IC.

## Results

| Configuration | Best IC (epochs 1-30) | Best IC (epochs 31-45) | Best epoch |
|---|---:|---:|---:|
| Price, seed 42 | 0.039783 | 0.024460 | 27 |
| News, seed 42 | 0.043052 | 0.029843 | 27 |
| Price, seed 123 | 0.037514 | 0.034097 | 27 |
| News, seed 123 | 0.034261 | 0.020186 | 27 |

## Interpretation

Extending training to 45 epochs did not improve the best
validation ranking score in any of the four experiments.

All four runs selected epoch 27 as their best checkpoint.

The additional epochs produced lower peak validation IC
than the first 30 epochs, consistent with deteriorating
validation performance after the earlier optimum.

These results support the adequacy of the original
30-epoch budget for the tested configurations.

## Limitations

- Only two random seeds were tested for each condition.
- Performance was assessed on the 2022 validation split.
- No independent test-set performance improvement is claimed.
- The decline does not by itself prove overfitting.

## Slurm jobs

- 62198273: price, seed 42
- 62198274: news, seed 42
- 62198275: price, seed 123
- 62198276: news, seed 123
