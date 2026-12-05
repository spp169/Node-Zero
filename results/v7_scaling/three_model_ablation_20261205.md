# V7 matched six-seed architecture comparison

December 5, 2026

## Experimental configuration

- 16 NVIDIA A100 GPUs across four nodes
- Four Transformer layers, hidden dimension 256
- Eight attention heads
- 12 epochs, maximum 120 training steps per epoch
- Per-GPU batch size 1
- Price learning rate: 0.0003
- News learning rate: 0.0001
- Rank weight: 0.003
- Relative weight: 0.5
- Checkpoint selection: best validation daily Spearman IC
- Training period: 2010–2021
- Validation period: 2022

## Model results

| Model | Mean IC | Sample standard deviation |
|---|---:|---:|
| Price only | 0.032859 | 0.003845 |
| Price + news | 0.033098 | 0.004997 |
| Price + news + graph | 0.036610 | 0.005912 |

## Paired statistical comparisons

| Comparison | Mean difference | Relative change | Improved seeds | 95% t interval | Exact sign-flip p |
|---|---:|---:|---:|---:|---:|
| News vs price | +0.000239 | +0.73% | 3/6 | [-0.005934, +0.006412] | 0.93750 |
| Graph vs news | +0.003512 | +10.61% | 5/6 | [+0.000138, +0.006886] | 0.06250 |
| Graph vs price | +0.003751 | +11.42% | 4/6 | [-0.002934, +0.010437] | 0.25000 |

## Limitations

- Results are best observed 2022 validation IC, not held-out test performance.
- Six seeds provide exploratory evidence, not definitive statistical proof.
- Seed variation does not measure uncertainty across independent market periods.
- Exact sign-flip tests assume exchangeable signs under the null.
- Reported p-values are unadjusted for multiple comparisons.
- Previous graph and no-graph values are imported at published six-decimal precision.
- Two historical jobs failed GPU monitoring checks but recorded all training epochs.
- Their GPU utilization measurements must not be treated as valid.
- Representative training configurations match; historical source revisions and all individual configurations have not been independently verified.
- These experiments are distinct from V7 Large and do not alter the frozen 2023 backtest.
- Relative IC improvements are not investment returns.

## Reproduction

Price-only configurations and raw metrics:
`experiments/v7_price_baseline/`.

Historical graph comparison:
`results/v7_scaling/graph_ablation_6seed_20261202.csv`.
